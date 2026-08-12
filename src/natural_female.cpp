#include <clap/clap.h>
#include <clap/ext/params.h>
#include <cmath>
#include <complex>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>

namespace {

constexpr uint32_t N = 1024;
constexpr uint32_t HOP = 512;
constexpr float PI = 3.14159265358979323846f;

// Stable CLAP parameter IDs.
enum : clap_id {
    PARAM_PITCH = 1,
    PARAM_FORMANT = 2,
    PARAM_LOW_RESONANCE = 3,
    PARAM_WARMTH = 4,
    PARAM_PRESENCE = 5,
    PARAM_MIX = 6
};

struct Plugin {
    clap_plugin_t clap{};
    const clap_host_t* host{};

    float sample_rate{48000.0f};
    // Audio parameters. They are read by the audio thread only; CLAP parameter
    // events are applied inside process(), so there are no locks/allocations.
    float pitch_semitones{2.5f};
    float formant_ratio{1.20f};
    float low_res_cut_db{3.0f};
    float warmth{0.55f};
    float presence{0.15f};
    float mix{1.0f};

    std::vector<float> in_hist;
    std::vector<float> out_ring;
    uint64_t in_pos{0};
    uint64_t next_frame{N};

    std::vector<float> window;
    std::vector<std::complex<float>> spec;
    std::vector<std::complex<float>> tmp;
    std::vector<float> logmag;
    std::vector<float> env;
    std::vector<float> env_shift;
    std::vector<float> shifted_mag;
    std::vector<float> src_mag;
    std::vector<float> frame;

    Plugin(const clap_host_t* h) : host(h),
        in_hist(8192, 0.0f), out_ring(8192, 0.0f),
        window(N), spec(N), tmp(N), logmag(N), env(N), env_shift(N),
        shifted_mag(N), src_mag(N), frame(N)
    {
        for (uint32_t i = 0; i < N; ++i)
            window[i] = 0.5f - 0.5f * std::cos(2.0f * PI * (float)i / (float)(N - 1));
    }

    static void fft(std::vector<std::complex<float>>& a, bool inverse) {
        const size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            float ang = 2.0f * PI / (float)len * (inverse ? 1.0f : -1.0f);
            std::complex<float> wlen(std::cos(ang), std::sin(ang));
            for (size_t i = 0; i < n; i += len) {
                std::complex<float> w(1, 0);
                for (size_t j = 0; j < len / 2; ++j) {
                    auto u = a[i + j], v = a[i + j + len / 2] * w;
                    a[i + j] = u + v;
                    a[i + j + len / 2] = u - v;
                    w *= wlen;
                }
            }
        }
        if (inverse)
            for (auto& x : a) x /= (float)n;
    }

    float hist_at(uint64_t p) const { return in_hist[p % in_hist.size()]; }
    float& out_at(uint64_t p) { return out_ring[p % out_ring.size()]; }

    // Interpolated magnitude lookup for positive-frequency bins. The spectrum
    // is mirrored by FFT, so we use the same mapping on both halves.
    float mag_at(const std::vector<float>& mags, float bin) const {
        if (bin <= 0.0f) return mags[0];
        if (bin >= (float)(N - 1)) return mags[N - 1];
        uint32_t i = (uint32_t)bin;
        float f = bin - (float)i;
        return mags[i] * (1.0f - f) + mags[i + 1] * f;
    }

    void process_frame(uint64_t center) {
        const uint64_t start = center - N;
        for (uint32_t i = 0; i < N; ++i)
            frame[i] = hist_at(start + i) * window[i];

        for (uint32_t i = 0; i < N; ++i)
            spec[i] = std::complex<float>(frame[i], 0.0f);
        fft(spec, false);

        for (uint32_t k = 0; k < N; ++k)
            logmag[k] = std::log(std::max(std::abs(spec[k]), 1e-7f));

        // Smooth spectral envelope using a low-quefrency real cepstrum.
        for (uint32_t k = 0; k < N; ++k)
            tmp[k] = std::complex<float>(logmag[k], 0.0f);
        fft(tmp, true);
        constexpr int LIFTER = 36;
        for (uint32_t q = LIFTER + 1; q < N - LIFTER; ++q)
            tmp[q] = 0.0f;
        fft(tmp, false);
        for (uint32_t k = 0; k < N; ++k)
            env[k] = tmp[k].real();

        // Formant control: shift only the smooth envelope, not the fine
        // harmonic structure. This is the key to keeping pitch independent.
        for (uint32_t k = 0; k < N; ++k) {
            float src = (float)k / std::max(formant_ratio, 0.5f);
            env_shift[k] = mag_at(env, src);
        }

        // Pitch control: frequency-domain harmonic relocation. Formant
        // correction is then applied to the relocated spectrum, making the
        // pitch control independent from the envelope control. This is a
        // lightweight low-latency approximation, not neural voice conversion.
        const float pitch_ratio = std::pow(2.0f, pitch_semitones / 12.0f);
        for (uint32_t k = 0; k < N; ++k)
            src_mag[k] = std::abs(spec[k]);

        // Work on the positive-frequency half, then explicitly mirror it so
        // the inverse FFT remains a real-valued signal.
        for (uint32_t k = 0; k <= N / 2; ++k) {
            float src_bin = (float)k / std::max(pitch_ratio, 0.5f);
            shifted_mag[k] = mag_at(src_mag, src_bin);
        }
        for (uint32_t k = N / 2 + 1; k < N; ++k)
            shifted_mag[k] = shifted_mag[N - k];

        // Rebuild a spectral envelope from the original envelope at the
        // pitch-relocated frequency. Then apply a low-frequency resonance
        // reduction and a gentle warmth/presence contour.
        for (uint32_t k = 0; k <= N / 2; ++k) {
            float f = (float)k * sample_rate / (float)N;
            float src_env_bin = ((float)k / std::max(pitch_ratio, 0.5f)) / std::max(formant_ratio, 0.5f);
            float target_env = mag_at(env, src_env_bin);
            float base_env = mag_at(env, (float)k);
            float delta = target_env - base_env;

            float low = std::exp(-f / 650.0f);
            float low_cut = std::pow(10.0f, -(low_res_cut_db / 20.0f) * low);
            float low_mid = std::exp(-0.5f * std::pow((f - 950.0f) / 850.0f, 2.0f));
            float warm_gain = std::pow(10.0f, (0.9f * warmth * low_mid) / 20.0f);
            float pres_gain = 1.0f + presence * 0.18f * std::exp(-0.5f * std::pow((f - 3200.0f) / 1800.0f, 2.0f));

            float mag = shifted_mag[k] * std::exp(std::clamp(delta, -2.5f, 2.5f));
            mag *= low_cut * warm_gain * pres_gain;
            mag = std::clamp(mag, 0.0f, 4000.0f);

            float phase = std::atan2(spec[k].imag(), spec[k].real());
            spec[k] = std::polar(mag, phase);
        }
        for (uint32_t k = N / 2 + 1; k < N; ++k)
            spec[k] = std::conj(spec[N - k]);

        fft(spec, true);

        const uint64_t out_start = center - N;
        for (uint32_t i = 0; i < N; ++i)
            out_at(out_start + i) += spec[i].real() * window[i];
    }

    bool init() {
        std::fill(in_hist.begin(), in_hist.end(), 0.0f);
        std::fill(out_ring.begin(), out_ring.end(), 0.0f);
        in_pos = 0;
        next_frame = N;
        return true;
    }

    void activate(double sr) {
        sample_rate = (float)sr;
        init();
    }

    void set_param(clap_id id, double value) {
        switch (id) {
            case PARAM_PITCH: pitch_semitones = (float)std::clamp(value, -6.0, 6.0); break;
            case PARAM_FORMANT: formant_ratio = (float)std::clamp(value, 1.0, 1.35); break;
            case PARAM_LOW_RESONANCE: low_res_cut_db = (float)std::clamp(value, 0.0, 12.0); break;
            case PARAM_WARMTH: warmth = (float)std::clamp(value, 0.0, 1.0); break;
            case PARAM_PRESENCE: presence = (float)std::clamp(value, 0.0, 1.0); break;
            case PARAM_MIX: mix = (float)std::clamp(value, 0.0, 1.0); break;
            default: break;
        }
    }

    void process(const clap_process_t* p) {
        if (!p || p->audio_inputs_count == 0 || p->audio_outputs_count == 0) return;
        auto* in = p->audio_inputs[0].data32[0];
        auto* out = p->audio_outputs[0].data32[0];
        if (!in || !out) return;

        uint32_t ev_index = 0;
        uint32_t ev_count = p->in_events ? p->in_events->size(p->in_events) : 0;

        for (uint32_t i = 0; i < p->frames_count; ++i) {
            while (ev_index < ev_count) {
                const clap_event_header_t* h = p->in_events->get(p->in_events, ev_index);
                if (!h || h->time > i) break;
                if (h->space_id == CLAP_CORE_EVENT_SPACE_ID && h->type == CLAP_EVENT_PARAM_VALUE &&
                    h->size >= sizeof(clap_event_param_value_t)) {
                    const auto* e = reinterpret_cast<const clap_event_param_value_t*>(h);
                    set_param(e->param_id, e->value);
                }
                ++ev_index;
            }

            float dry = in[i];
            in_hist[in_pos % in_hist.size()] = dry;
            ++in_pos;

            if (in_pos >= next_frame) {
                process_frame(next_frame);
                next_frame += HOP;
            }

            const uint64_t read_pos = (in_pos > N) ? (in_pos - N) : 0;
            float wet = out_at(read_pos);
            out_at(read_pos) = 0.0f;
            // Hann OLA with 50% overlap needs a small gain compensation.
            wet *= 1.3333333f;
            out[i] = dry * (1.0f - mix) + wet * mix;
        }
    }
};

static const clap_plugin_descriptor_t DESC = {
    CLAP_VERSION_INIT,
    "com.openai.naturalfemale.formant.v2",
    "Natural Female Formant V2",
    "OpenAI",
    "https://github.com/free-audio/clap",
    nullptr,
    nullptr,
    "0.2.0",
    "Low-latency formant-envelope voice shaper with independent pitch control.",
    (const char*[]){CLAP_PLUGIN_FEATURE_AUDIO_EFFECT, CLAP_PLUGIN_FEATURE_MONO, CLAP_PLUGIN_FEATURE_PHASE_VOCODER, nullptr}
};

static bool init(const clap_plugin_t*) { return true; }
static void destroy(const clap_plugin_t* p) { delete static_cast<Plugin*>(p->plugin_data); }
static bool activate(const clap_plugin_t* p, double sr, uint32_t, uint32_t) {
    auto* x = static_cast<Plugin*>(p->plugin_data); x->activate(sr); return true;
}
static void deactivate(const clap_plugin_t*) {}
static bool start(const clap_plugin_t*) { return true; }
static void stop(const clap_plugin_t*) {}
static void reset(const clap_plugin_t* p) { static_cast<Plugin*>(p->plugin_data)->init(); }

static uint32_t in_count(const clap_plugin_t*, bool) { return 1; }
static bool port_get(const clap_plugin_t*, uint32_t index, bool is_input, clap_audio_port_info_t* info) {
    if (index != 0 || !info) return false;
    info->id = 0;
    std::strncpy(info->name, is_input ? "Input" : "Output", sizeof(info->name));
    info->name[sizeof(info->name) - 1] = 0;
    info->channel_count = 1;
    info->flags = CLAP_AUDIO_PORT_IS_MAIN;
    info->port_type = CLAP_PORT_MONO;
    info->in_place_pair = CLAP_INVALID_ID;
    return true;
}
static const clap_plugin_audio_ports_t AUDIO_PORTS = {in_count, port_get};

static uint32_t params_count(const clap_plugin_t*) { return 6; }

static bool params_get_info(const clap_plugin_t*, uint32_t index, clap_param_info_t* info) {
    if (!info || index >= 6) return false;
    std::memset(info, 0, sizeof(*info));
    info->flags = CLAP_PARAM_IS_AUTOMATABLE | CLAP_PARAM_REQUIRES_PROCESS;
    info->module[0] = 0;
    switch (index) {
        case 0:
            info->id = PARAM_PITCH; std::strncpy(info->name, "Pitch", sizeof(info->name));
            info->min_value = -6.0; info->max_value = 6.0; info->default_value = 2.5; break;
        case 1:
            info->id = PARAM_FORMANT; std::strncpy(info->name, "Formant", sizeof(info->name));
            info->min_value = 1.0; info->max_value = 1.35; info->default_value = 1.20; break;
        case 2:
            info->id = PARAM_LOW_RESONANCE; std::strncpy(info->name, "Low Resonance Cut", sizeof(info->name));
            info->min_value = 0.0; info->max_value = 12.0; info->default_value = 3.0; break;
        case 3:
            info->id = PARAM_WARMTH; std::strncpy(info->name, "Warmth", sizeof(info->name));
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.55; break;
        case 4:
            info->id = PARAM_PRESENCE; std::strncpy(info->name, "Presence", sizeof(info->name));
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.15; break;
        case 5:
            info->id = PARAM_MIX; std::strncpy(info->name, "Mix", sizeof(info->name));
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 1.0; break;
    }
    info->name[sizeof(info->name) - 1] = 0;
    return true;
}

static bool params_get_value(const clap_plugin_t* p, clap_id id, double* value) {
    if (!value) return false;
    const auto* x = static_cast<const Plugin*>(p->plugin_data);
    switch (id) {
        case PARAM_PITCH: *value = x->pitch_semitones; return true;
        case PARAM_FORMANT: *value = x->formant_ratio; return true;
        case PARAM_LOW_RESONANCE: *value = x->low_res_cut_db; return true;
        case PARAM_WARMTH: *value = x->warmth; return true;
        case PARAM_PRESENCE: *value = x->presence; return true;
        case PARAM_MIX: *value = x->mix; return true;
        default: return false;
    }
}

static bool params_value_to_text(const clap_plugin_t*, clap_id id, double value, char* out, uint32_t cap) {
    if (!out || cap == 0) return false;
    char buf[64];
    switch (id) {
        case PARAM_PITCH: std::snprintf(buf, sizeof(buf), "%+.1f st", value); break;
        case PARAM_FORMANT: std::snprintf(buf, sizeof(buf), "%.2fx", value); break;
        case PARAM_LOW_RESONANCE: std::snprintf(buf, sizeof(buf), "%.1f dB", value); break;
        case PARAM_WARMTH: std::snprintf(buf, sizeof(buf), "%.0f%%", value * 100.0); break;
        case PARAM_PRESENCE: std::snprintf(buf, sizeof(buf), "%.0f%%", value * 100.0); break;
        case PARAM_MIX: std::snprintf(buf, sizeof(buf), "%.0f%%", value * 100.0); break;
        default: return false;
    }
    std::strncpy(out, buf, cap);
    out[cap - 1] = 0;
    return true;
}

static bool params_text_to_value(const clap_plugin_t*, clap_id id, const char* text, double* value) {
    if (!text || !value) return false;
    char* end = nullptr;
    double v = std::strtod(text, &end);
    if (end == text) return false;
    switch (id) {
        case PARAM_PITCH: *value = std::clamp(v, -6.0, 6.0); return true;
        case PARAM_FORMANT: *value = std::clamp(v, 1.0, 1.35); return true;
        case PARAM_LOW_RESONANCE: *value = std::clamp(v, 0.0, 12.0); return true;
        case PARAM_WARMTH: *value = std::clamp(v > 1.0 ? v / 100.0 : v, 0.0, 1.0); return true;
        case PARAM_PRESENCE: *value = std::clamp(v > 1.0 ? v / 100.0 : v, 0.0, 1.0); return true;
        case PARAM_MIX: *value = std::clamp(v > 1.0 ? v / 100.0 : v, 0.0, 1.0); return true;
        default: return false;
    }
}

static void params_flush(const clap_plugin_t* p, const clap_input_events_t* in, const clap_output_events_t*) {
    if (!in) return;
    auto* x = static_cast<Plugin*>(p->plugin_data);
    const uint32_t n = in->size(in);
    for (uint32_t i = 0; i < n; ++i) {
        const clap_event_header_t* h = in->get(in, i);
        if (h && h->space_id == CLAP_CORE_EVENT_SPACE_ID && h->type == CLAP_EVENT_PARAM_VALUE &&
            h->size >= sizeof(clap_event_param_value_t)) {
            const auto* e = reinterpret_cast<const clap_event_param_value_t*>(h);
            x->set_param(e->param_id, e->value);
        }
    }
}

static const clap_plugin_params_t PARAMS = {
    params_count, params_get_info, params_get_value,
    params_value_to_text, params_text_to_value, params_flush
};

static const void* ext(const clap_plugin_t*, const char* id) {
    if (std::strcmp(id, CLAP_EXT_AUDIO_PORTS) == 0) return &AUDIO_PORTS;
    if (std::strcmp(id, CLAP_EXT_PARAMS) == 0) return &PARAMS;
    return nullptr;
}
static clap_process_status process(const clap_plugin_t* p, const clap_process_t* pr) {
    static_cast<Plugin*>(p->plugin_data)->process(pr);
    return CLAP_PROCESS_CONTINUE;
}
static void main_thread(const clap_plugin_t*) {}

static clap_plugin_t* create(const clap_host_t* host) {
    auto* x = new Plugin(host);
    x->clap.desc = &DESC;
    x->clap.plugin_data = x;
    x->clap.init = init;
    x->clap.destroy = destroy;
    x->clap.activate = activate;
    x->clap.deactivate = deactivate;
    x->clap.start_processing = start;
    x->clap.stop_processing = stop;
    x->clap.reset = reset;
    x->clap.process = process;
    x->clap.get_extension = ext;
    x->clap.on_main_thread = main_thread;
    return &x->clap;
}

static uint32_t count(const clap_plugin_factory_t*) { return 1; }
static const clap_plugin_descriptor_t* desc(const clap_plugin_factory_t*, uint32_t i) { return i == 0 ? &DESC : nullptr; }
static const clap_plugin_t* make(const clap_plugin_factory_t*, const clap_host_t* h, const char* id) {
    return std::strcmp(id, DESC.id) == 0 ? create(h) : nullptr;
}
static const clap_plugin_factory_t FACTORY = {count, desc, make};
static bool entry_init(const char*) { return true; }
static void entry_deinit() {}
static const void* get_factory(const char* id) {
    return std::strcmp(id, CLAP_PLUGIN_FACTORY_ID) == 0 ? &FACTORY : nullptr;
}

} // namespace

extern "C" CLAP_EXPORT const clap_plugin_entry_t clap_entry = {
    CLAP_VERSION_INIT,
    entry_init,
    entry_deinit,
    get_factory
};
