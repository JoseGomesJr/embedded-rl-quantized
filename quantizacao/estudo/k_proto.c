/* Protótipo de estudo (KERNEL-PROPRIO.md §6): laços internos K1/K2 e epílogo, só para contar
 * instruções no GCC do Zephyr SDK. Não é o kernel final (dims fixas 32x32, sem testes).
 *   arm-zephyr-eabi-gcc -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard -O3 -S k_proto.c */
#include <stdint.h>
#include <string.h>
#include <arm_acle.h>
static inline uint32_t sxtb16_ror8(uint32_t x){ uint32_t r; __asm("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(x)); return r; }
static inline uint32_t ld32(const void *p){ uint32_t v; memcpy(&v,p,4); return v; }
#define IN 32
#define OUT 32
/* K1: pesos int8 (SXTB16/ROR8), entrada pré-expandida int16 "unordered", 4 linhas */
void k1(const int8_t *w, const uint32_t *xin /*IN/2 words*/, const int32_t *bias, int32_t *acc_out){
  for(int r=0;r<OUT;r+=4){
    int32_t a0=bias[r],a1=bias[r+1],a2=bias[r+2],a3=bias[r+3];
    const int8_t *w0=w+r*IN;
    #pragma GCC unroll 8
    for(int c=0;c<IN;c+=4){
      uint32_t xe=xin[c/2], xo=xin[c/2+1];
      uint32_t v;
      v=ld32(w0+c);        a0=__smlad(__sxtb16(v),xe,a0); a0=__smlad(sxtb16_ror8(v),xo,a0);
      v=ld32(w0+IN+c);     a1=__smlad(__sxtb16(v),xe,a1); a1=__smlad(sxtb16_ror8(v),xo,a1);
      v=ld32(w0+2*IN+c);   a2=__smlad(__sxtb16(v),xe,a2); a2=__smlad(sxtb16_ror8(v),xo,a2);
      v=ld32(w0+3*IN+c);   a3=__smlad(__sxtb16(v),xe,a3); a3=__smlad(sxtb16_ror8(v),xo,a3);
    }
    acc_out[r]=a0;acc_out[r+1]=a1;acc_out[r+2]=a2;acc_out[r+3]=a3;
  }
}
/* K2: pesos int16 pré-expandidos (LDR + SMLAD), 4 linhas */
void k2(const uint32_t *w /*OUT*IN/2*/, const uint32_t *xin, const int32_t *bias, int32_t *acc_out){
  for(int r=0;r<OUT;r+=4){
    int32_t a0=bias[r],a1=bias[r+1],a2=bias[r+2],a3=bias[r+3];
    const uint32_t *w0=w+r*(IN/2);
    #pragma GCC unroll 16
    for(int c=0;c<IN/2;c++){
      uint32_t x=xin[c];
      a0=__smlad(w0[c],x,a0); a1=__smlad(w0[IN/2+c],x,a1);
      a2=__smlad(w0[IN+c],x,a2); a3=__smlad(w0[3*IN/2+c],x,a3);
    }
    acc_out[r]=a0;acc_out[r+1]=a1;acc_out[r+2]=a2;acc_out[r+3]=a3;
  }
}
/* epílogo: single rounding com shift constante + SSAT + LUT */
static inline int8_t epi(int32_t acc, int32_t m0, const int8_t *lut){
  int64_t p=(int64_t)acc*m0 + (1LL<<(31+6-1));
  int32_t q=(int32_t)(p>>(31+6));
  q=__ssat(q-128+128,8);
  return lut[(uint8_t)(q+128)];
}
void epilog(const int32_t *acc, const int32_t *m0, const int8_t *lut, int8_t *y){
  for(int r=0;r<OUT;r++) y[r]=epi(acc[r],m0[r],lut);
}
