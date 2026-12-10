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
                    constexpr int8_t memory[] = {-127, -107, -70, 56, -21, -4, -20, 10, -127, -82, -116, -82, -5, -17, -27, 30, 127, 61, 114, 59, 40, -47, 13, -9, -74, -77, -41, -127, -63, -14, -20, -26, -127, -62, 6, 113, -43, 5, -9, 21, -127, -94, -124, 111, 39, -16, -36, -29, 58, 113, -18, -9, -127, -55, -33, -50, 127, 90, 108, 84, 29, -10, -13, 3, 5, 90, -6, 30, -127, 63, 27, 58, -127, -63, -61, 80, -15, 15, 13, -4, 127, 34, 48, 62, 25, -7, -12, 28, 1, 18, 15, 127, -84, 121, 71, 63, -127, -94, -87, -56, -30, -13, 4, 31, 36, -127, -3, -77, 49, -26, -2, -16, 127, 16, 41, -66, 13, -18, 18, -32, 106, 127, 107, -36, -27, 34, 9, 29, 127, 50, 61, 59, 57, 9, -37, 1, -127, -46, -65, -48, -63, 1, -12, 4, 127, 85, 83, -59, 70, -11, 41, 3, -88, -88, -127, 22, 13, -37, -33, -18, 29, -107, -20, -127, 2, 45, 38, 7, 114, 92, 127, 13, 15, -3, -26, -1, 127, 92, 77, -21, 37, 16, -4, 4, -38, -127, -99, -126, -60, -13, 15, 8, 3, -32, 0, -127, 4, 30, 29, 29, -87, 18, 70, -28, 121, 127, 72, 79, 127, 49, 83, -15, 11, -10, -4, 6, 68, 127, 85, -106, -8, 56, 9, -31, -62, 127, -51, 105, -36, -23, -11, 10, -104, -25, -127, 3, -9, -35, -18, -26, 108, 47, 26, 127, -5, -39, -1, -24, 114, 4, -7, -127, 0, -10, -19, 5};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32, 8>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.FE90DEP-8f, 0X1.353DD8P-7f, 0X1.D7BC0CP-8f, 0X1.24F20CP-7f, 0X1.016A1EP-7f, 0X1.F4D4DP-8f, 0X1.1EF0DP-7f, 0X1.132B74P-7f, 0X1.0F66CEP-7f, 0X1.4DAC56P-7f, 0X1.7116EAP-7f, 0X1.6304E4P-8f, 0X1.2E84CEP-7f, 0X1.163528P-6f, 0X1.84BFE2P-7f, 0X1.EDC83P-8f, 0X1.203DA6P-7f, 0X1.2DDB5P-7f, 0X1.FB0DAAP-8f, 0X1.6EE4DEP-7f, 0X1.AEC676P-8f, 0X1.40AF24P-7f, 0X1.5108EAP-7f, 0X1.202D0CP-7f, 0X1.00C82P-6f, 0X1.39091CP-8f, 0X1.6C92BP-7f, 0X1.E90E34P-8f, 0X1.3D09D2P-7f, 0X1.16B97EP-7f, 0X1.79F3E8P-7f, 0X1.9772A8P-7f};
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
                    constexpr float memory[] = {-0X1.5F3116P-2f, -0X1.2FF9CAP-2f, 0X1.870214P-4f, 0X1.BEC1ECP-5f, 0X1.550FDP-3f, -0X1.096F02P-1f, -0X1.388CAAP-2f, 0X1.DB629EP-4f, 0X1.604544P-1f, -0X1.89A66P-5f, 0X1.B61D9EP-5f, 0X1.F5E9C2P-2f, -0X1.BC55F8P-2f, 0X1.16C9A8P+0f, -0X1.0C3D82P-2f, 0X1.1BC418P-1f, -0X1.81D9DEP-6f, 0X1.5BA496P-3f, -0X1.C716B2P-2f, 0X1.B6036P-1f, -0X1.7080B8P-1f, -0X1.DCE812P-3f, 0X1.54A872P-1f, 0X1.A64BFEP-4f, -0X1.11747EP-2f, 0X1.2A7E7EP-5f, -0X1.CD2B5EP-3f, -0X1.482C28P-2f, -0X1.DA3522P-1f, 0X1.6B50EAP-1f, 0X1.0BE9DCP-2f, -0X1.0D2D5EP-3f};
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
                    constexpr int8_t memory[] = {23, 110, -40, 42, -51, 29, 7, -97, -47, 12, -84, -73, 74, -46, 53, -49, -32, 12, 40, -35, 45, -20, -68, 26, 102, -1, -11, 45, 28, -22, -127, 33, -39, -102, 50, -61, -50, 3, 1, 127, 42, -28, 49, -27, -95, 82, 13, 9, 39, -27, 23, 60, 35, -7, -49, -19, -89, -36, 11, -45, 12, -73, 110, -2, 6, 46, -20, 57, 39, 0, -66, -51, 37, 55, -27, 36, 6, 102, -45, 21, -47, 52, -65, 127, -27, -105, -16, 29, 25, 33, -76, -84, -68, 83, -7, -39, -13, -6, -54, 47, 106, 25, 28, -16, 103, 49, -18, 74, 74, -47, -43, 89, -99, 104, -111, -60, -40, -49, -32, 78, 127, -4, 2, 49, 71, 9, 12, -1, 6, -2, -30, -36, 85, -16, -86, -35, 14, 106, -58, 99, 15, 48, -120, 26, -66, 77, -126, 127, -50, -97, 24, -9, -28, 38, -73, -84, -66, 35, 60, -118, 17, 61, -2, 85, 63, -33, 9, 2, 24, -15, -72, -1, 23, 6, -18, -52, -57, 19, 41, -46, 65, -83, -43, -30, 127, -38, -44, -3, -27, 18, -46, -59, 3, -73, 52, -52, -18, 32, 63, 56, -56, -20, 73, -17, -24, -127, 36, 0, 52, -76, 76, -127, 10, 89, -16, -88, -35, -29, 93, 36, 56, -94, 27, -1, -6, 37, -18, 39, -72, -2, 11, -23, -42, -70, 22, -70, 24, -21, 127, -33, 34, -35, 45, -14, 0, 7, 1, 46, 12, -41, 52, 44, 4, -38, -30, 100, -20, 56, -6, 127, -9, -13, 46, -28, 10, -40, -52, 3, -17, 45, -1, 43, -21, 48, -53, -25, -66, 14, -20, 76, 10, -33, -6, 36, -39, 20, -86, 69, -17, -86, 30, -87, -69, 48, -22, 40, -55, -81, 21, -74, -8, 61, -57, -58, 89, -48, -31, 21, -25, 45, 78, -105, -127, -62, 56, -25, -46, -52, 35, 83, 57, -13, -23, -32, 62, 88, -16, 24, -18, 73, -24, -25, 1, -23, -32, -32, 27, 16, -25, 1, 27, -21, -42, -80, -60, 16, -36, -7, 15, -18, 64, -127, -121, -116, 36, -25, -46, -119, -39, 62, 52, -102, 1, 10, -120, 93, 42, 102, -14, -21, 17, 14, -68, 20, 127, -42, -43, 40, 18, 32, -81, -4, 28, 84, 8, -38, 43, 10, -16, 31, 70, 26, 3, 0, 71, -28, -8, 17, 17, -20, 32, -45, 0, 59, -43, 23, -29, 19, -127, -37, 13, -80, 11, 35, 100, 63, -17, 29, -85, 77, 31, -1, 17, -36, 2, 22, -92, -39, 108, -87, -117, 77, -13, 113, -30, 38, 19, -51, 18, -4, 54, 45, 44, 34, 58, -71, -125, 12, -18, -62, 35, -51, -10, 9, 68, 67, -40, -41, 61, -31, -26, -121, 45, 10, 57, -75, 65, -127, 30, 97, -21, -80, -33, -21, 73, 70, 79, -88, 28, 13, 36, 100, -54, 73, -19, -54, -17, -97, 89, 13, -127, 58, -9, -86, -55, 14, -87, 77, -9, -74, -20, -17, -15, 69, 43, 34, -19, 66, 57, -61, -9, -66, -15, 81, -29, -58, 87, -75, 45, 3, 37, -3, -108, -22, -25, 5, -49, -12, -53, 119, -86, -85, 23, 59, -89, 76, 64, 98, -60, 4, 89, 57, -126, 17, -9, 74, -42, 65, 63, 14, -88, -74, 67, 73, -62, 25, 27, 127, -82, 36, -44, 62, -76, 117, -33, -115, 29, 95, 19, 31, -85, -70, -92, 116, -23, -46, 88, 72, -38, 32, 31, 92, 22, -56, -53, 66, -21, -3, 95, -77, -51, -70, -21, 11, 8, -6, 52, -23, -127, 49, 32, -30, -34, -24, 70, -31, -52, -47, -46, -127, 66, -45, 42, -41, 5, 82, 61, 15, 70, 49, -122, 57, -17, 63, 48, -29, -44, 10, -78, 15, 64, -68, -107, -9, -7, -58, -39, 4, 123, -37, 15, 127, -57, 71, 0, 9, 49, -50, -58, 41, -116, -69, 48, -5, -30, -20, -38, 20, -9, -9, -40, -2, -77, 70, 0, -18, -37, 13, 45, 8, -105, 22, -63, -122, 89, -127, -40, 36, -68, 74, -42, -11, 28, 9, -49, 52, -2, -56, 91, -115, 30, 41, 42, 10, 13, -59, 23, 95, 72, 8, 65, 26, 67, -27, 78, 1, -127, 87, 73, 8, -29, 4, -9, -19, -42, 52, 37, -96, -17, 52, 3, 40, 20, -78, 71, -60, 55, 91, -37, -30, -44, -56, -27, -60, -118, 24, -7, -32, -43, -99, 18, 1, -79, 57, -57, -52, -8, 44, -38, 69, 86, -36, 109, -127, 12, 21, -28, -20, 20, -123, -92, -30, -4, -73, -60, -32, 111, 74, -19, -123, -52, 29, -35, 16, 58, 58, 13, 54, -7, 41, -127, -32, -54, -2, 0, -28, -29, -29, -48, -3, 75, -111, -19, -63, -15, 58, -6, -28, 24, -33, 22, 13, -10, 25, 34, -13, -73, -55, 71, 57, -55, 7, -8, 109, -78, -2, -47, 78, -99, 127, -40, -100, -1, 48, 12, 27, -77, -76, -52, 90, -21, -38, -27, -33, 35, -46, -36, 4, 72, 61, -43, -37, 40, -36, -13, -127, 60, 4, 45, -70, 60, -117, 24, 108, -11, -40, -26, -2, 80, 65, 54, -76, 22, 21, 0, 67, 44, 22, 65, -68, 103, -23, -3, 84, -43, 61, 82, 10, -24, 8, -59, 127, -51, -37, -37, -42, -70, 30, 114, 62, -23, 33, -1, -59, -94, -22, -27, 28, 10, 21, 15, -38, -27, 102, 25, -8, 100, 69, -28, 29, 13, -63, 121, -122, 66, 81, -21, 33, 97, -104, -127, 1, 7, 13, 30, 69, 61, -27, 49, 127, -50, 61, -32, 74, 7, -89, -84, 3, -51, -52, 114, -37, 26, -82, -59, 16, 10, -18, 68, -47, -111, 59, 123, -4, -9, 5, 38, -30, -106, 10, 21, -79, 127, -85, -27, 78, -34, 112, 42, -57, 97, 5, -29, -54, -16, 38, 111, -25, -102, -10, -77, 9, -51, 7, -41, -15, 69, -3, -70, 1, 117, 70, -12, 56, -57, 45, -10, -47, -54, -85, 43, 26, -58, 8, 28, 127, -20, 44, -53, 79, -50, 88, 16, -63, 9, 109, 66, -1, -52, -12, -63, 71, -64, 75};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 32, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.5B2968P-7f, 0X1.30217AP-9f, 0X1.1ECE42P-7f, 0X1.231508P-9f, 0X1.19F82CP-8f, 0X1.B14C9EP-9f, 0X1.02C9ECP-7f, 0X1.D82C72P-8f, 0X1.8D8ECP-8f, 0X1.4AD2B2P-9f, 0X1.00F186P-7f, 0X1.2B4132P-7f, 0X1.77A04EP-8f, 0X1.2486B2P-9f, 0X1.1DE2D2P-7f, 0X1.3EB5BP-9f, 0X1.D79C22P-10f, 0X1.E993A8P-8f, 0X1.A8155EP-7f, 0X1.1E8FE2P-7f, 0X1.64DD9EP-8f, 0X1.7C96B8P-9f, 0X1.009B94P-9f, 0X1.5055B6P-9f, 0X1.38AA64P-9f, 0X1.8EB73EP-8f, 0X1.4197E4P-7f, 0X1.30060AP-9f, 0X1.27143P-9f, 0X1.EF888AP-8f, 0X1.EE056P-10f, 0X1.BEC076P-8f};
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
                    constexpr float memory[] = {-0X1.A52762P-3f, -0X1.E79CAAP-4f, 0X1.ED249AP-2f, -0X1.04DE02P-3f, 0X1.462CDCP-2f, 0X1.4CC976P-4f, -0X1.6319F8P-2f, -0X1.B81D46P-4f, 0X1.9AA2CP-5f, -0X1.6F805AP-9f, -0X1.13696P-5f, 0X1.DF6FF4P-2f, -0X1.21076CP-4f, 0X1.4EBB42P-3f, -0X1.E084CEP-2f, 0X1.19E562P-3f, 0X1.65E328P-5f, 0X1.51C5BP-2f, -0X1.070CFAP-1f, 0X1.3F3654P-2f, -0X1.86EEB6P-6f, 0X1.F61EE2P-5f, 0X1.0A29B2P-3f, -0X1.232A4CP-3f, -0X1.69B49P-6f, 0X1.E00BDAP-2f, -0X1.C5C3C2P-2f, 0X1.7939A6P-7f, -0X1.5CEF24P-3f, -0X1.66E692P-7f, -0X1.ADBAAP-6f, 0X1.DB262CP-3f};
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
                    constexpr int8_t memory[] = {-96, 1, -69, -8, -34, -1, 78, 49, -64, 4, -55, 127, 17, -2, 81, -6, -3, -81, -123, 98, -40, 15, -3, 5, -4, -48, 83, -5, 3, -78, -1, -60};
                    using SHAPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Shape<unsigned long, 1, 32>;
                    using SPEC = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::Specification<int8_t, unsigned long, SHAPE, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::tensor::RowMajorStride<SHAPE>, true>;
                    using CONTAINER_TYPE = RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::Tensor<SPEC>;
                    constexpr CONTAINER_TYPE container = {(int8_t*)memory}; 
                }
                namespace scales_memory {
                    constexpr float memory[] = {0X1.3C352P-8f};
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
                    constexpr float memory[] = {0X1.2B858EP-5f};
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