/*
 * ABI C da política RLtools embarcada (ator TD3 do robô balancer).
 *
 * Todo o C++ do RLtools fica confinado em policy.cpp; nenhum tipo C++ atravessa
 * esta fronteira, então o resto da aplicação Zephyr pode ser C puro.
 */
#ifndef POLICY_H
#define POLICY_H

#ifdef __cplusplus
extern "C" {
#endif

/* Dimensões da política, extraídas do checkpoint em tempo de compilação. */
unsigned int policy_input_dim(void);
unsigned int policy_output_dim(void);

/*
 * Rastreabilidade: nome da run de treino (sim/balancer/out/<run>) e versão do
 * pacote pip rltools que exportou o checkpoint (o checkpoint TD3 não vem do fork).
 */
const char *policy_checkpoint_name(void);
const char *policy_rltools_version(void);

/* Id do artefato.
 */
const char *policy_artifact_name(void);

/*
 * Self-test numérico.
 *
 * Avalia a política sobre os pares observação -> ação de referência gravados no
 * treino (reference.h: observações reais de um episódio do BalancerEnv) e
 * devolve o erro absoluto médio. Se max_abs_diff não for NULL, recebe o maior
 * |diff| elemento a elemento. Limiar de aceite: 1e-5 (mesmo critério de
 * src/rl/zoo/load_checkpoint_code.cpp no RLtools).
 */
float policy_selftest(float *max_abs_diff);

/*
 * Inferência isolada, para a medição de ciclos: policy_set_pair() carrega a
 * observação n do reference.h e policy_evaluate() roda só a política.
 * Chamar policy_selftest() antes (ela inicializa a política).
 */
void policy_set_pair(unsigned int n);
void policy_evaluate(void);

/* Quantos pares de referência e quantos valores de saída eles somam. */
unsigned int policy_selftest_num_pairs(void);
unsigned int policy_selftest_num_values(void);

#ifdef __cplusplus
}
#endif

#endif /* POLICY_H */
