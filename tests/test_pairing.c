/* Compile with cc -O2 -std=c11 tests/test_pairing.c -lm -o /tmp/test_pairing */
#define main dgdm_main
#include "../SphericalDM.c"
#undef main
#include <assert.h>
int main(void){
    Particle p[6]={0};
    double radii[]={.01,.02,.055,.17,.18,2.01};
    for(int i=0;i<6;i++)p[i].r=radii[i];
    recoil_shell_kpc=.04;recoil_build(p,6);
    unsigned expected[]={0,0,1,0,0,6};
    for(int i=0;i<6;i++)for(int t=0;t<1000;t++){
        uint64_t before=recoil_levels[expected[i]];
        int j=recoil_partner(p,6,i);
        assert(j!=i&&j>=0&&j<6);
        assert(recoil_levels[expected[i]]==before+1);
        double width=ldexp(recoil_shell_kpc,expected[i]);
        assert(floor(p[i].r/width)==floor(p[j].r/width));
    }
    assert(recoil_attempts==6000&&recoil_expanded==2000);
    recoil_report(); puts("Adaptive shell tests passed"); return 0;
}
