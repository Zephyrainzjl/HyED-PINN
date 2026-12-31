// CPU inference for the three-field HyED-PINN network.
//
// The caller owns all buffers. Parameters use row-major linear weights followed
// by biases, in the same order as the snapshot builder in native.py.
// No PyTorch headers, external BLAS implementation or persistent state required.
//
// Compile as a C++17 shared library with optimization enabled. The exported
// functions have C linkage and accept contiguous float32 or float64 arrays.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hyed {

using Size = std::size_t;

constexpr Size feature_count = 10;
constexpr Size head_width = 96;
constexpr Size projected_width = 11;
constexpr Size expert_input = projected_width + 1;
constexpr Size expert_count = 3;
constexpr Size field_count = 2 * expert_count;

enum class Status : int {
    ok = 0,
    invalid_pointer = 1,
    parameter_count = 2,
    input_size = 3,
    output_size = 4,
    invalid_batch = 5,
};

template <Size In, Size Out>
constexpr Size parameter_count() {
    return Out * (In + 1);
}

constexpr Size encoder_parameters =
    parameter_count<feature_count, head_width>() +
    parameter_count<head_width, projected_width>();

constexpr Size expert_parameters =
    parameter_count<expert_input, 4>() +
    parameter_count<4, 8>() +
    parameter_count<8, 16>() +
    parameter_count<16, 8>() +
    parameter_count<8, 2>();

constexpr Size readout_parameters =
    parameter_count<field_count, 32>() +
    parameter_count<32, 16>() +
    parameter_count<16, 1>();

constexpr Size total_parameters =
    encoder_parameters + expert_count * expert_parameters + readout_parameters;

template <typename T, Size N>
using Vector = std::array<T, N>;

// A projection consumes its parameter span once, while constructing the
// network view. Inference then reuses the same pointers across the batch.
template <typename T, Size In, Size Out>
class Linear {
public:
    explicit Linear(const T*& cursor) noexcept
        : weight_(cursor), bias_(cursor + In * Out) {
        cursor += parameter_count<In, Out>();
    }

    template <bool Relu = false>
    Vector<T, Out> apply(const T* input) const noexcept {
        Vector<T, Out> result;
        for (Size row = 0; row < Out; ++row) {
            const T* coefficients = weight_ + row * In;
            T acc = T(0);
            for (Size column = 0; column < In; ++column) {
                acc += input[column] * coefficients[column];
            }
            acc += bias_[row];
            if constexpr (Relu) {
                // Comparison preserves NaNs, as in the tensor implementation.
                acc = acc < T(0) ? T(0) : acc;
            }
            result[row] = acc;
        }
        return result;
    }

private:
    const T* weight_;
    const T* bias_;
};

template <typename T>
class Encoder {
public:
    explicit Encoder(const T*& cursor) noexcept
        : value_(cursor), projection_(cursor) {}

    Vector<T, expert_input> operator()(const T* sample) const noexcept {
        // A single token gives a unit softmax per head in evaluation mode.
        // Concatenating heads restores the original order of the value vector.
        const auto value = value_.apply(sample + 1);
        const auto encoded = projection_.apply(value.data());
        Vector<T, expert_input> result;
        result[0] = sample[0];
        std::copy(encoded.begin(), encoded.end(), result.begin() + 1);
        return result;
    }

private:
    Linear<T, feature_count, head_width> value_;
    Linear<T, head_width, projected_width> projection_;
};

template <typename T>
class Expert {
public:
    explicit Expert(const T*& cursor) noexcept
        : first_(cursor),
          second_(cursor),
          third_(cursor),
          fourth_(cursor),
          response_(cursor) {}

    Vector<T, 2> operator()(const T* input) const noexcept {
        const auto a = first_.template apply<true>(input);
        const auto b = second_.template apply<true>(a.data());
        const auto c = third_.template apply<true>(b.data());
        const auto d = fourth_.template apply<true>(c.data());
        return response_.apply(d.data());
    }

private:
    Linear<T, expert_input, 4> first_;
    Linear<T, 4, 8> second_;
    Linear<T, 8, 16> third_;
    Linear<T, 16, 8> fourth_;
    Linear<T, 8, 2> response_;
};

template <typename T>
class Readout {
public:
    explicit Readout(const T*& cursor) noexcept
        : first_(cursor), second_(cursor), output_(cursor) {}

    T operator()(const T* fields) const noexcept {
        const auto a = first_.template apply<true>(fields);
        const auto b = second_.template apply<true>(a.data());
        return output_.apply(b.data())[0];
    }

private:
    Linear<T, field_count, 32> first_;
    Linear<T, 32, 16> second_;
    Linear<T, 16, 1> output_;
};

template <typename T>
class Network {
public:
    explicit Network(const T* cursor) noexcept
        : encoder_(cursor),
          thermal_(cursor),
          electrical_(cursor),
          mechanical_(cursor),
          readout_(cursor) {}

    T operator()(const T* sample) const noexcept {
        const auto features = encoder_(sample);
        const auto temperature = thermal_(features.data());
        const auto potential = electrical_(features.data());
        const auto stress = mechanical_(features.data());

        // The readout consumes electrical channels before thermal channels.
        // The auxiliary gated scalar does not enter this projection.
        const Vector<T, field_count> fields = {
            potential[0], potential[1],
            temperature[0], temperature[1],
            stress[0], stress[1],
        };
        return readout_(fields.data());
    }

private:
    Encoder<T> encoder_;
    Expert<T> thermal_;
    Expert<T> electrical_;
    Expert<T> mechanical_;
    Readout<T> readout_;
};

template <typename T>
int predict(const T* parameters, Size count,
            const T* input, Size input_elements,
            T* output, Size output_elements,
            Size batch) noexcept {
    constexpr Size stride = feature_count + 1;
    if (count != total_parameters) {
        return static_cast<int>(Status::parameter_count);
    }
    if (batch > std::numeric_limits<Size>::max() / stride) {
        return static_cast<int>(Status::invalid_batch);
    }
    if (input_elements != batch * stride) {
        return static_cast<int>(Status::input_size);
    }
    if (output_elements != batch) {
        return static_cast<int>(Status::output_size);
    }
    if (batch == 0) {
        return static_cast<int>(Status::ok);
    }
    if (!parameters || !input || !output) {
        return static_cast<int>(Status::invalid_pointer);
    }

    const Network<T> network(parameters);
    for (Size index = 0; index < batch; ++index) {
        output[index] = network(input + index * stride);
    }
    return static_cast<int>(Status::ok);
}

}  // namespace hyed

extern "C" {

std::uint32_t hyed_abi_version() noexcept {
    return 1;
}

std::size_t hyed_parameter_count() noexcept {
    return hyed::total_parameters;
}

int hyed_predict_f32(
    const float* parameters, std::size_t count,
    const float* input, std::size_t input_elements,
    float* output, std::size_t output_elements,
    std::size_t batch) noexcept {
    return hyed::predict(parameters, count, input, input_elements,
                         output, output_elements, batch);
}

int hyed_predict_f64(
    const double* parameters, std::size_t count,
    const double* input, std::size_t input_elements,
    double* output, std::size_t output_elements,
    std::size_t batch) noexcept {
    return hyed::predict(parameters, count, input, input_elements,
                         output, output_elements, batch);
}

}  // extern "C"
