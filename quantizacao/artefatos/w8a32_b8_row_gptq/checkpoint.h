#include <rl_tools/nn/parameters/quantized_w8a32.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
#include <rl_tools/nn/layers/dense/layer.h>
#include <rl_tools/numeric_types/policy.h>
#include <rl_tools/nn_models/mlp/network.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
#include <rl_tools/nn/layers/dense/layer.h>
#include <rl_tools/numeric_types/policy.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
// NOTE: This code export assumes that the endianness of the target platform is the same as the endianness of the source platform
#include <rl_tools/containers/tensor/tensor.h>
#include <rl_tools/nn/parameters/parameters.h>
#include <rl_tools/nn/layers/dense/layer.h>
#include <rl_tools/numeric_types/policy.h>
#include <rl_tools/nn_models/sequential/model.h>
#include <rl_tools/nn/layers/td3_sampling/layer.h>
#include <rl_tools/nn_models/sequential/model.h>
namespace policy {
    namespace layer_0 {
        namespace input_layer {
            namespace weights {
                namespace values_memory {
                    constexpr int8_t memory[] = {-12, 42, 127, -122, 30, 10, 7, -6, -34, -127, -31, 6, -45, -16, -14, 11, 52, -1, -4, 127, 8, 9, 7, 18, 25, 9, -20, 127, -3, -4, 2, -4, 71, 33, 0, -127, 20, 8, 7, -3, 127, -10, 106, -81, 25, 12, -4, 14, -122, -18, -127, -35, -3, -16, 3, -29, 89, -8, 39, -127, -6, -2, -8, -2, 59, 51, 31, -127, -25, -1, 5, -5, 14, 81, -114, 42, 127, 5, 38, 0, 127, 40, -14, -30, -32, 7, 10, -5, -40, -127, -7, 22, 10, 17, -10, -11, -13, 3, 6, -127, 2, 1, 1, -2, -10, -127, -17, 5, -5, 9, 0, -11, -60, -52, -127, 9, -21, 2, -1, 4, 98, 123, 55, 53, 127, 36, -12, 16, 127, 121, 85, -69, -5, -5, 14, -19, -37, -127, 18, -67, 38, -10, -23, 4, 127, 126, 121, 0, 10, 28, -41, 37, 33, 66, 127, 73, -3, -6, 0, -3, 100, -107, -127, -18, -22, -9, -23, -8, -60, 16, 99, 127, 21, 20, -6, 22, -114, -127, -106, 36, -2, -3, -10, -19, 93, -93, -127, 1, -39, -30, -25, -9, 127, -13, -13, -9, -2, -5, 1, -6, -91, 9, -96, -127, 85, 22, -7, -5, -89, 106, -114, -127, -1, -5, 4, 45, -82, -127, -74, -15, -11, -1, -8, 3, -1, 58, 83, 127, -2, -3, -7, -2, 127, -65, -48, 63, -15, -14, -3, -22, 3, 34, 127, 70, 10, -7, -4, 5, 31, 9, 19, -127, 22, 10, 9, 19};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32, 8>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.0566CP-6f, 0X1.9D1008P-7f, 0X1.E7CB18P-7f, 0X1.8CD2EEP-5f, 0X1.23C9BAP-5f, 0X1.78D838P-6f, 0X1.DB1F9CP-7f, 0X1.3F00B6P-6f, 0X1.2AEB82P-5f, 0X1.585B02P-7f, 0X1.A2C40CP-6f, 0X1.816C5CP-6f, 0X1.0942C8P-4f, 0X1.857CFEP-6f, 0X1.E8766P-6f, 0X1.550AA8P-7f, 0X1.65A83P-6f, 0X1.BB158CP-6f, 0X1.442996P-7f, 0X1.A76BF6P-6f, 0X1.0569DEP-6f, 0X1.111988P-5f, 0X1.D9F026P-7f, 0X1.4D8534P-6f, 0X1.4D8E78P-5f, 0X1.6957BCP-7f, 0X1.444026P-7f, 0X1.982722P-6f, 0X1.4E48E2P-6f, 0X1.4381FEP-6f, 0X1.0A5DCCP-5f, 0X1.7A7E24P-6f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename values_memory::SPEC::TI, typename values_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Input, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Weights, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32::Instance<PARAMETER_SPEC> parameters = {values_memory::container, scales_memory::container};
            }
            namespace biases {
                namespace parameters_memory {
                    constexpr float memory[] = {0X1.65B4BAP+0f, -0X1.CE91A4P-2f, -0X1.46BC38P+0f, -0X1.ECA7B4P-1f, -0X1.676416P+0f, -0X1.BA36A4P-1f, -0X1.5ADDE6P-1f, -0X1.3C44BP-4f, -0X1.AADE5AP-1f, -0X1.6DD85P-1f, -0X1.0CF03AP-1f, 0X1.D0BA4CP-2f, -0X1.6C982P-1f, 0X1.039F52P-3f, -0X1.7415DEP-5f, 0X1.63E7B8P+0f, -0X1.55C1ECP+0f, -0X1.B160EAP-1f, -0X1.4B24B6P-1f, -0X1.46D11P-1f, -0X1.4B699P+0f, -0X1.692EB4P+0f, 0X1.86CC1P+0f, -0X1.3761DAP+0f, 0X1.07E41AP+0f, -0X1.AA825CP+0f, 0X1.720EFEP-1f, -0X1.6DC00AP+0f, -0X1.8FACB8P-2f, 0X1.7623F2P+0f, 0X1.D799B4P-1f, -0X1.432F74P+0f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename parameters_memory::SPEC::TI, typename parameters_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Input, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Biases, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Instance<PARAMETER_SPEC> parameters = {parameters_memory::container};
            }
        }
        namespace input_layer {
            using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
            using CONFIG = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Configuration<TYPE_POLICY, unsigned long, 32, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::activation_functions::ActivationFunction::FAST_TANH, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::DefaultInitializer<TYPE_POLICY, unsigned long>, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Input>; 
            using TEMPLATE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::BindConfiguration<CONFIG>;
            using INPUT_SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 1, 8>;
            using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>;
            using TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
            constexpr TYPE module = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory_function(){return T_TYPE{weights::parameters, biases::parameters};}
        }
        namespace hidden_layer_0 {
            namespace weights {
                namespace values_memory {
                    constexpr int8_t memory[] = {27, 10, 5, 25, 58, -70, -2, -59, -13, -127, 3, -33, 9, 44, 27, 8, -44, 31, -61, -18, -50, 7, 87, 6, -6, -14, 26, 17, -58, 47, -22, 11, 49, 7, 56, 75, 52, 101, 14, -53, -127, 14, 44, -37, -24, 7, -57, -3, -23, -22, 30, -21, 10, -17, -52, -40, -90, -37, -57, -10, 105, -6, 20, -71, -22, -24, 99, 90, -85, -2, 11, -13, -77, -2, 5, -26, -127, -33, -30, -3, -19, 12, 1, -8, 5, 27, 58, -64, -41, 33, 16, 17, 112, 51, 39, -53, 36, -13, -6, -20, -37, -23, -75, 8, 60, 67, -127, 109, -4, 6, -37, -1, -77, -41, 17, 33, -58, -55, -19, -26, 52, -73, 37, -48, -4, 110, 24, -65, 45, 30, -127, -41, 36, 35, -23, 7, 109, 42, 6, -41, 53, 45, 25, 11, -60, -1, 50, -52, -20, -30, -3, 70, 78, 26, 24, 9, -31, -8, -5, 30, 67, -80, 28, -67, -14, 33, -92, 32, 95, -46, -6, 30, -53, -46, -62, 62, 11, -21, 6, 90, -44, -1, 30, 58, 28, -105, -3, -127, 60, -14, 29, -64, -51, 61, -9, 22, 19, 9, 79, -30, -36, -13, 17, 25, 3, 47, -23, -93, 21, 59, -9, -30, 72, 14, -16, 17, 1, 60, -23, 127, -6, -58, -9, 45, -17, -18, -46, -53, 87, 6, 18, 73, 127, -26, -23, 25, 61, -6, 53, 21, -50, -1, 6, 35, -28, -36, 17, 54, 67, 27, 41, -26, -114, 14, 26, 20, -9, 9, -103, -97, 44, -68, 14, 127, 78, -47, 21, 29, 5, -6, 32, -3, -60, 11, -49, 23, 27, 15, 36, 28, 13, -7, 3, -39, -85, -59, -62, 30, -47, 9, 13, 127, 38, 28, -29, -16, -31, 14, 11, 47, -10, 13, 24, -14, 28, 8, -4, -38, -116, 7, -26, 19, -37, 18, -6, 39, 7, -43, -56, 30, 14, 35, 35, -7, -74, 7, -30, 22, 20, 78, 79, 10, -42, -41, -19, 56, -51, -21, -20, -4, -127, 70, 47, 59, -18, -33, -11, -70, 43, -27, -11, -91, -1, -11, 80, 71, -56, 1, -9, -21, -90, 8, 38, -29, -127, 13, -20, 8, -4, 1, 23, 10, -9, 19, 2, -9, -23, -11, -52, -21, 81, -6, 45, -56, 16, 3, -75, -126, 44, 8, -34, 42, 94, -33, -10, -48, 127, 30, 23, 84, -17, -35, -54, -42, -39, -69, 90, -48, 14, -23, 17, -68, -5, 14, 47, -3, 37, 7, 63, -71, 55, 6, -6, -34, -72, 17, 44, 11, 127, -41, -39, -16, 8, -75, 57, -39, 22, -19, -89, 1, -54, -40, -41, -3, 79, 50, 19, -79, -55, 10, 5, 24, -33, 34, 33, -68, 42, 7, -25, 49, 127, -13, -43, 16, -60, -23, -31, -48, 58, -63, 13, -22, -50, 14, 12, 34, -68, -12, -45, 12, -16, 37, 44, 18, -113, 28, -38, -127, -97, 74, 28, 24, -92, -24, -45, 9, 9, -97, 9, -27, -21, -46, 13, -53, -4, -14, -5, -48, 0, 61, 28, -100, -9, 10, -68, -127, 57, 2, 54, 24, 73, 22, -40, 2, 19, 29, -18, -4, 24, 7, -17, -12, 7, 0, -34, 45, 44, -25, 26, 76, -92, -23, -60, 92, 30, -67, 1, -17, -37, 103, 2, 15, 68, 34, 47, 27, 127, -75, -86, 58, 19, -24, 76, 80, 1, -42, -24, 4, -19, -94, 34, -41, -2, -1, -37, -7, 40, -28, -36, 39, -127, -4, -41, 4, -82, 1, 36, -22, -109, -4, 7, -3, 52, 0, 39, -33, 33, -31, 25, 36, 31, -44, 58, -40, 11, -2, -35, 83, 20, -11, 41, 12, 11, 64, -18, 16, -3, -10, 19, -27, -34, -10, -36, -14, 98, 31, 70, 56, 51, 9, -127, 28, 42, -9, -19, -7, 66, -7, 34, -4, 6, -7, 14, -1, -7, -18, -43, -17, 30, 0, 9, 3, -16, -42, -4, 20, -39, -127, -41, 37, -25, 19, 113, -4, 39, -2, 31, -9, 25, 1, 21, -14, 68, 1, -2, -39, -13, -19, -35, 72, 102, -15, -3, 29, 55, -4, -33, -7, -22, -49, 15, 44, 47, -29, 17, 38, 50, -84, 18, -66, 25, 127, 4, -78, 103, 46, -28, 24, 99, -100, 42, 68, 45, -2, 110, 32, -73, 72, 54, -78, -40, 98, -1, 14, 106, 6, 21, -34, -55, 127, -38, 71, 23, -33, 37, 89, -112, 18, -64, 41, 108, -1, -36, -54, -127, -68, 62, -19, 69, 46, 1, -120, -1, 87, -24, -42, 78, 28, 40, -42, -51, -21, 29, 59, -57, 49, -25, 113, -3, -3, -5, 32, -46, -39, 46, -17, 48, 40, -2, 16, -63, -9, 4, 56, -127, -83, -31, -61, -9, -40, 108, 1, 7, -76, 1, -22, -108, 69, -10, -91, 36, -39, -1, -57, -26, -8, -11, -58, 21, 25, -22, 26, -46, -28, -33, -8, -73, -77, -1, -83, -12, -127, 43, -8, -36, -46, -28, -39, 66, 24, -4, -107, -14, -36, -20, 2, -20, -97, -27, 48, 98, 40, 43, 8, -25, 38, -27, 53, -40, 59, 41, 0, 46, 6, 15, 124, 17, -66, 110, -33, 8, -126, -73, -100, -65, 5, 53, 69, 117, -17, 3, -66, 17, 12, -34, 25, -49, -56, -52, -7, -117, 48, -55, 39, -6, -85, 61, -61, -28, -68, 20, -42, 2, -2, -127, -2, 29, -3, -2, 43, -18, -17, -30, -93, -74, -84, -70, -5, -32, 3, -17, -62, -127, -9, -114, -113, -19, -120, 53, 0, 10, -15, 33, -56, 17, 15, -33, -21, -18, -23, 127, 8, -41, -3, 42, 15, -38, 21, 0, -62, -71, 81, 21, -19, 37, -20, -33, 51, -11, 17, -13, 3, -70, -19, -61, 31, 92, 58, 14, -33, -66, -73, 1, 99, -122, -14, -32, -68, -18, 48, -40, 94, -27, -39, 30, -5, -28, -127, 29, 22, -23, 9, 10, -56, 2, -6, -49, -69, 36, 80, 40, -80, 83, 46, 11, -82, -96, -62, -74, -98, -89, 67, 49, -27, -90, 22, 8, -29, 113, -26, 120, -10, 65, -127, -97, -27, -29, 36, -83, 88, 100, 25, 55, 29};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.17CE9CP-6f, 0X1.5215CAP-7f, 0X1.19DDE8P-6f, 0X1.39DDEEP-6f, 0X1.A3D62P-7f, 0X1.6FFA1CP-6f, 0X1.2548CCP-5f, 0X1.AE3624P-7f, 0X1.873DC6P-7f, 0X1.5F2C54P-6f, 0X1.C15384P-7f, 0X1.422FD8P-6f, 0X1.130E3EP-6f, 0X1.066AF6P-6f, 0X1.52A3D2P-7f, 0X1.1E0488P-6f, 0X1.70C1BCP-7f, 0X1.206936P-7f, 0X1.51052CP-7f, 0X1.2411C2P-5f, 0X1.27FE7CP-6f, 0X1.EC6A78P-6f, 0X1.83DD4EP-7f, 0X1.09F39CP-7f, 0X1.2DC39CP-6f, 0X1.53361AP-6f, 0X1.3695D6P-7f, 0X1.6A720CP-7f, 0X1.00229AP-6f, 0X1.AD0622P-7f, 0X1.D32708P-7f, 0X1.0A8168P-7f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename values_memory::SPEC::TI, typename values_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Normal, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Weights, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32::Instance<PARAMETER_SPEC> parameters = {values_memory::container, scales_memory::container};
            }
            namespace biases {
                namespace parameters_memory {
                    constexpr float memory[] = {-0X1.EBAC6CP-2f, -0X1.1895ACP-1f, -0X1.D1C1EEP-1f, 0X1.42DAB2P-1f, 0X1.13E98AP-1f, 0X1.52F0B6P-5f, -0X1.93A7AP-1f, 0X1.4678EAP-3f, 0X1.83A4B6P-4f, -0X1.53CD48P-1f, -0X1.1DB56AP-4f, -0X1.73395P-2f, 0X1.3FD6FEP-1f, -0X1.0339ECP+0f, 0X1.E4F24CP-4f, -0X1.213F94P-2f, 0X1.61BF92P-2f, -0X1.51297CP-2f, 0X1.7268DP-3f, -0X1.F2AA5EP-4f, 0X1.F3D592P-7f, 0X1.8965A2P-1f, -0X1.2C318CP-1f, 0X1.0FE382P-2f, 0X1.ECF7C2P-1f, 0X1.6A6F3CP-1f, 0X1.DF68D8P-2f, 0X1.590678P-3f, 0X1.4064DCP-1f, -0X1.EC1FA8P-3f, -0X1.8ACEBAP-3f, -0X1.237086P-1f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename parameters_memory::SPEC::TI, typename parameters_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Normal, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Biases, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Instance<PARAMETER_SPEC> parameters = {parameters_memory::container};
            }
        }
        namespace hidden_layer_0 {
            using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
            using CONFIG = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Configuration<TYPE_POLICY, unsigned long, 32, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::activation_functions::ActivationFunction::FAST_TANH, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::DefaultInitializer<TYPE_POLICY, unsigned long>, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Normal>; 
            using TEMPLATE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::BindConfiguration<CONFIG>;
            using INPUT_SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 1, 32>;
            using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>;
            using TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
            constexpr TYPE module = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory_function(){return T_TYPE{weights::parameters, biases::parameters};}
        }
        namespace output_layer {
            namespace weights {
                namespace values_memory {
                    constexpr int8_t memory[] = {-29, 31, -22, 30, 25, 40, 127, -35, 15, -53, -41, 30, -42, 46, -41, -27, 40, 17, 33, 63, -28, 56, -11, -38, -30, 51, 11, 19, 57, -22, 32, -27};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.A4DA56P-6f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename values_memory::SPEC::TI, typename values_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Output, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Weights, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32::Instance<PARAMETER_SPEC> parameters = {values_memory::container, scales_memory::container};
            }
            namespace biases {
                namespace parameters_memory {
                    constexpr float memory[] = {0X1.FE1F08P-4f};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<float, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(float*)memory}; 
                }
                using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
                using PARAMETER_SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Specification<TYPE_POLICY, typename parameters_memory::SPEC::TI, typename parameters_memory::SPEC::SHAPE, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Output, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::categories::Biases, true, true>;
                constexpr RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::Plain::Instance<PARAMETER_SPEC> parameters = {parameters_memory::container};
            }
        }
        namespace output_layer {
            using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
            using CONFIG = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Configuration<TYPE_POLICY, unsigned long, 1, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::activation_functions::ActivationFunction::TANH, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::DefaultInitializer<TYPE_POLICY, unsigned long>, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::groups::Output>; 
            using TEMPLATE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::BindConfiguration<CONFIG>;
            using INPUT_SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 1, 32>;
            using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>;
            using TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
            constexpr TYPE module = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory = {weights::parameters, biases::parameters};
            template <typename T_TYPE = TYPE>
            constexpr T_TYPE factory_function(){return T_TYPE{weights::parameters, biases::parameters};}
        }
        using TYPE_POLICY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>;
        using CONFIG = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::mlp::Configuration<TYPE_POLICY, unsigned long, 1, 3, 32, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::activation_functions::ActivationFunction::FAST_TANH, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::activation_functions::ActivationFunction::TANH, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::dense::DefaultInitializer<TYPE_POLICY, unsigned long>>; 
        using TEMPLATE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::mlp::BindConfiguration<CONFIG>;
        using INPUT_SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 1, 8>;
        using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>;
        using TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::mlp::NeuralNetwork<CONFIG, CAPABILITY, INPUT_SHAPE>;
        constexpr TYPE module = {input_layer::factory<TYPE::SPEC::INPUT_LAYER>, {hidden_layer_0::factory<TYPE::SPEC::HIDDEN_LAYER>}, output_layer::factory<TYPE::SPEC::OUTPUT_LAYER>};
        template <typename T_TYPE = TYPE>
        constexpr T_TYPE factory = {input_layer::factory<typename T_TYPE::SPEC::INPUT_LAYER>, {hidden_layer_0::factory<typename T_TYPE::SPEC::HIDDEN_LAYER>}, output_layer::factory<typename T_TYPE::SPEC::OUTPUT_LAYER>};
        template <typename T_TYPE = TYPE>
        constexpr T_TYPE factory_function(){return T_TYPE{input_layer::factory_function<typename T_TYPE::SPEC::INPUT_LAYER>(), {hidden_layer_0::factory_function<typename T_TYPE::SPEC::HIDDEN_LAYER>()}, output_layer::factory_function<typename T_TYPE::SPEC::OUTPUT_LAYER>()};}
    }
    namespace layer_1 {
        using PARAMETERS = struct PARAMETERS{            static constexpr float STD = 0.1;
        };
        using CONFIG = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::td3_sampling::Configuration<RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>, unsigned long, PARAMETERS>; 
        using TEMPLATE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::td3_sampling::BindConfiguration<CONFIG>;
        using INPUT_SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 1, 1>;
        using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, false>;
        using TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::layers::td3_sampling::Layer<CONFIG, CAPABILITY, INPUT_SHAPE>;
        constexpr TYPE module = {};
        template <typename T_TYPE = TYPE>
        constexpr T_TYPE factory = {};
        template <typename T_TYPE = TYPE>
        constexpr T_TYPE factory_function(){return T_TYPE{};}
    }
    namespace model_definition {
        using CAPABILITY = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::capability::Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>; 
        template <typename T_CONTENT, typename T_NEXT_MODULE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::sequential::OutputModule>
        using Module = typename RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::sequential::Module<T_CONTENT, T_NEXT_MODULE>;
        using MODULE_CHAIN = Module<layer_0::TEMPLATE, Module<layer_1::TEMPLATE>>;
        using MODEL = typename RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn_models::sequential::Build<CAPABILITY, MODULE_CHAIN, layer_0::INPUT_SHAPE>;
    }
    using TYPE = model_definition::MODEL;
    constexpr TYPE module = {layer_0::factory<TYPE::CONTENT>, {layer_1::factory<TYPE::NEXT_MODULE::CONTENT>, {}}};
    template <typename T_TYPE = TYPE>
    constexpr T_TYPE factory = {layer_0::factory<typename T_TYPE::CONTENT>, {layer_1::factory<typename T_TYPE::NEXT_MODULE::CONTENT>, {}}};
    template <typename T_TYPE = TYPE>
    constexpr T_TYPE factory_function(){return T_TYPE{layer_0::factory_function<typename T_TYPE::CONTENT>(), {layer_1::factory_function<typename T_TYPE::NEXT_MODULE::CONTENT>(), {}}};}
}