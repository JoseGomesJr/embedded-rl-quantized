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
                    constexpr int8_t memory[] = {-12, 42, 127, -122, 30, 10, 7, -5, -34, -127, -30, 6, -45, -16, -14, 10, 52, -1, -4, 127, 8, 9, 6, 18, 25, 9, -21, 127, -3, -4, 2, -4, 71, 33, 0, -127, 20, 9, 7, -3, 127, -10, 106, -81, 25, 12, -3, 14, -122, -18, -127, -35, -3, -17, 4, -29, 89, -8, 39, -127, -6, -2, -8, -2, 59, 51, 31, -127, -25, 0, 5, -5, 14, 81, -114, 42, 127, 5, 37, 0, 127, 40, -14, -30, -32, 7, 10, -5, -40, -127, -7, 22, 10, 17, -10, -11, -13, 3, 6, -127, 2, 1, 1, -2, -10, -127, -17, 5, -5, 9, 0, -10, -60, -52, -127, 9, -21, 2, -1, 4, 98, 123, 55, 53, 127, 36, -12, 16, 127, 121, 85, -69, -5, -5, 13, -19, -37, -127, 18, -67, 38, -9, -23, 4, 127, 126, 121, 0, 10, 28, -41, 38, 33, 66, 127, 73, -3, -6, 0, -2, 100, -107, -127, -18, -22, -9, -23, -8, -60, 16, 99, 127, 21, 20, -6, 22, -114, -127, -106, 36, -2, -3, -10, -19, 93, -93, -127, 1, -39, -30, -25, -9, 127, -13, -13, -9, -2, -5, 1, -6, -91, 9, -96, -127, 85, 23, -7, -5, -89, 106, -114, -127, -1, -5, 4, 45, -82, -127, -74, -15, -11, -1, -7, 3, -1, 58, 83, 127, -2, -3, -7, -2, 127, -65, -48, 63, -15, -14, -3, -23, 3, 34, 127, 70, 10, -7, -4, 5, 31, 9, 19, -127, 22, 10, 9, 19};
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
                    constexpr float memory[] = {0X1.65A1DP+0f, -0X1.CD7706P-2f, -0X1.46C98P+0f, -0X1.EE5B5AP-1f, -0X1.675348P+0f, -0X1.BA0332P-1f, -0X1.5A593AP-1f, -0X1.3D9E7CP-4f, -0X1.AA6974P-1f, -0X1.6E467CP-1f, -0X1.0C0798P-1f, 0X1.D1121AP-2f, -0X1.6D63DEP-1f, 0X1.044416P-3f, -0X1.61E37P-5f, 0X1.63A66CP+0f, -0X1.55B2CP+0f, -0X1.B00104P-1f, -0X1.4AD83EP-1f, -0X1.46BFFP-1f, -0X1.4B773AP+0f, -0X1.692DDP+0f, 0X1.86FD76P+0f, -0X1.377506P+0f, 0X1.07E502P+0f, -0X1.AA7FA8P+0f, 0X1.7257C8P-1f, -0X1.6D53C6P+0f, -0X1.8E7BAP-2f, 0X1.7625BCP+0f, 0X1.D869D6P-1f, -0X1.435254P+0f};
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
                    constexpr int8_t memory[] = {27, 10, 5, 25, 58, -70, -2, -59, -13, -127, 3, -33, 10, 44, 27, 8, -44, 31, -61, -18, -50, 7, 87, 6, -6, -14, 26, 16, -58, 47, -22, 10, 49, 7, 56, 75, 53, 101, 14, -53, -127, 14, 44, -36, -24, 7, -57, -3, -23, -22, 30, -21, 10, -18, -52, -40, -90, -37, -58, -11, 106, -6, 19, -72, -22, -24, 99, 90, -85, -2, 11, -13, -77, -2, 5, -26, -127, -32, -30, -3, -19, 12, 1, -8, 5, 27, 58, -64, -42, 33, 16, 17, 113, 51, 39, -53, 36, -13, -6, -20, -37, -23, -75, 8, 60, 67, -127, 109, -4, 6, -37, -1, -77, -41, 17, 33, -58, -55, -19, -27, 52, -74, 37, -48, -4, 110, 24, -65, 45, 30, -127, -41, 36, 35, -23, 8, 109, 42, 6, -41, 53, 45, 25, 11, -60, -1, 50, -52, -20, -29, -4, 69, 78, 26, 25, 9, -30, -8, -6, 30, 67, -80, 28, -67, -14, 33, -92, 31, 95, -46, -6, 30, -53, -46, -62, 62, 11, -21, 6, 90, -44, -1, 30, 58, 28, -105, -3, -127, 60, -15, 28, -64, -51, 61, -9, 22, 19, 9, 79, -30, -36, -13, 17, 25, 2, 47, -23, -93, 21, 59, -9, -30, 72, 14, -16, 17, 1, 60, -22, 127, -7, -58, -9, 46, -17, -18, -46, -53, 87, 6, 18, 73, 127, -26, -22, 25, 61, -6, 53, 21, -51, -1, 6, 35, -29, -36, 17, 54, 67, 27, 41, -25, -114, 14, 26, 20, -9, 9, -103, -97, 44, -68, 14, 127, 78, -47, 21, 29, 5, -6, 32, -3, -60, 11, -49, 23, 27, 15, 36, 27, 13, -7, 2, -39, -85, -59, -62, 30, -47, 9, 13, 127, 38, 28, -29, -16, -31, 14, 11, 47, -10, 13, 24, -14, 28, 8, -4, -38, -116, 7, -26, 19, -37, 18, -6, 38, 6, -43, -56, 30, 14, 35, 35, -7, -74, 7, -30, 22, 20, 77, 79, 10, -42, -41, -19, 55, -51, -21, -20, -4, -127, 70, 47, 59, -18, -33, -12, -69, 43, -28, -11, -91, -1, -11, 80, 71, -56, 1, -9, -21, -90, 8, 38, -29, -127, 13, -20, 8, -4, 1, 23, 10, -9, 19, 3, -9, -23, -11, -53, -21, 81, -7, 45, -57, 16, 3, -75, -126, 44, 8, -34, 42, 94, -33, -10, -48, 127, 30, 23, 84, -17, -35, -55, -42, -39, -69, 90, -48, 15, -23, 18, -68, -5, 13, 46, -4, 37, 7, 63, -71, 55, 6, -6, -34, -72, 18, 44, 11, 127, -41, -39, -16, 8, -75, 57, -39, 22, -19, -89, 1, -54, -39, -41, -3, 80, 51, 20, -78, -55, 10, 5, 24, -33, 34, 33, -68, 42, 7, -25, 49, 127, -13, -43, 16, -60, -23, -31, -48, 58, -63, 13, -22, -50, 14, 12, 34, -68, -12, -45, 12, -16, 37, 44, 18, -113, 28, -38, -127, -97, 74, 28, 23, -92, -24, -45, 9, 9, -98, 9, -27, -20, -46, 13, -53, -4, -13, -5, -47, -1, 61, 28, -100, -9, 10, -68, -127, 57, 2, 54, 24, 73, 22, -40, 2, 19, 28, -19, -4, 24, 7, -17, -12, 6, -1, -33, 46, 44, -25, 25, 76, -92, -23, -59, 93, 30, -67, 1, -17, -37, 103, 2, 15, 68, 34, 47, 27, 127, -75, -86, 58, 19, -24, 76, 80, 1, -42, -24, 4, -20, -94, 34, -41, -3, 0, -37, -6, 40, -28, -36, 39, -127, -4, -41, 4, -82, 1, 36, -22, -109, -4, 7, -3, 52, 0, 39, -32, 33, -31, 25, 36, 30, -44, 57, -40, 10, -2, -35, 83, 20, -11, 41, 12, 11, 64, -18, 16, -3, -10, 19, -27, -35, -9, -36, -14, 98, 31, 70, 56, 51, 9, -127, 28, 41, -9, -19, -7, 66, -7, 34, -4, 6, -7, 13, -1, -7, -18, -43, -16, 30, 0, 9, 3, -16, -43, -4, 20, -39, -127, -41, 37, -25, 18, 114, -3, 38, -2, 31, -8, 25, 2, 22, -14, 68, 1, -2, -39, -13, -19, -35, 72, 102, -15, -3, 29, 55, -4, -33, -7, -22, -49, 15, 44, 46, -29, 16, 38, 50, -84, 19, -66, 25, 127, 4, -79, 103, 46, -28, 24, 99, -100, 42, 68, 45, -1, 109, 32, -73, 72, 55, -78, -40, 98, -1, 14, 107, 5, 22, -34, -55, 127, -39, 71, 23, -34, 36, 88, -112, 18, -64, 41, 108, -1, -36, -54, -127, -67, 62, -20, 69, 47, 2, -120, -1, 86, -24, -42, 78, 28, 40, -42, -51, -21, 29, 59, -58, 48, -25, 113, -3, -3, -5, 32, -46, -39, 46, -17, 49, 40, -2, 16, -63, -10, 4, 56, -127, -83, -31, -61, -9, -39, 108, 1, 7, -76, 1, -22, -107, 69, -11, -91, 36, -39, -1, -57, -26, -8, -11, -58, 21, 25, -22, 26, -46, -28, -33, -8, -73, -78, -1, -83, -13, -127, 43, -8, -36, -46, -28, -39, 67, 24, -5, -107, -14, -36, -20, 2, -20, -97, -27, 48, 98, 40, 44, 8, -25, 38, -27, 53, -40, 59, 41, 0, 46, 5, 15, 124, 17, -66, 109, -33, 8, -127, -72, -100, -65, 5, 53, 69, 116, -18, 3, -66, 17, 13, -34, 25, -49, -55, -52, -7, -117, 48, -55, 39, -6, -85, 60, -61, -28, -69, 20, -43, 3, -2, -127, -2, 29, -3, -2, 43, -18, -17, -30, -93, -74, -84, -70, -5, -31, 3, -17, -62, -127, -9, -114, -114, -19, -120, 53, 0, 10, -15, 32, -56, 17, 15, -33, -22, -18, -23, 127, 8, -41, -3, 42, 16, -38, 21, 0, -62, -71, 81, 21, -19, 37, -20, -33, 50, -11, 18, -13, 3, -70, -19, -61, 31, 91, 59, 15, -33, -66, -73, 1, 99, -122, -14, -32, -68, -19, 48, -40, 94, -27, -38, 30, -5, -28, -127, 29, 22, -23, 9, 10, -56, 1, -6, -49, -69, 35, 81, 40, -79, 83, 46, 11, -82, -96, -63, -74, -98, -89, 67, 49, -27, -90, 22, 8, -29, 113, -26, 121, -10, 65, -127, -97, -28, -29, 36, -84, 88, 100, 24, 54, 28};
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
                    constexpr float memory[] = {-0X1.F15F6CP-2f, -0X1.18623AP-1f, -0X1.D18B4CP-1f, 0X1.3F027CP-1f, 0X1.138262P-1f, 0X1.908C2AP-5f, -0X1.96C2D8P-1f, 0X1.4DA922P-3f, 0X1.73946P-4f, -0X1.53585P-1f, -0X1.14F596P-4f, -0X1.741CP-2f, 0X1.3DC6D4P-1f, -0X1.02C1C6P+0f, 0X1.E00B62P-4f, -0X1.217E92P-2f, 0X1.6544F8P-2f, -0X1.502838P-2f, 0X1.717A58P-3f, -0X1.FBA8CAP-4f, 0X1.FC853EP-7f, 0X1.8689BP-1f, -0X1.2AA3D6P-1f, 0X1.0F0E5AP-2f, 0X1.ED204P-1f, 0X1.6DAD7P-1f, 0X1.E0ABC6P-2f, 0X1.59549EP-3f, 0X1.41275AP-1f, -0X1.ED68BP-3f, -0X1.8C21C2P-3f, -0X1.242DC4P-1f};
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
                    constexpr int8_t memory[] = {-29, 31, -22, 30, 25, 40, 127, -35, 15, -53, -41, 30, -42, 46, -41, -27, 40, 17, 33, 63, -28, 56, -11, -38, -30, 51, 11, 19, 56, -22, 32, -27};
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
                    constexpr float memory[] = {0X1.FA15F4P-4f};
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