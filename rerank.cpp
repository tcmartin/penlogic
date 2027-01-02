// Offline CPU distillation. Widths up to 6656 keep signed byte dot products in int32.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <utility>

template<typename T> int dot(const T* a,const T* b,int d) {
    int v=0;
    for(int j=0;j<d;j++) v+=int(a[j])*int(b[j]);
    return v;
}

extern "C" void shortlist(const int16_t* x,int n,int start,int end,int k,uint16_t* out) {
    constexpr int d=256;
    std::vector<float> norm(n);
    for(int i=0;i<n;i++)norm[i]=1.f/std::sqrt(float(dot(x+i*d,x+i*d,d)));
    std::vector<std::pair<float,int>> order(n);
    for(int i=start;i<end;i++){
        for(int j=0;j<n;j++)
            order[j]={j==i?1e6f:-dot(x+i*d,x+j*d,d)*norm[j],j};
        std::nth_element(order.begin(),order.begin()+k,order.end());
        for(int j=0;j<k;j++) *out++=order[j].second;
    }
}
extern "C" void add_view(const int8_t* x,int n,int d,int start,int end,int k,
                         const uint16_t* ids,float* out,float weight) {
    std::vector<float> norm(n);
    for(int i=0;i<n;i++)norm[i]=1.f/std::sqrt(float(std::max(1,dot(x+i*d,x+i*d,d))));
    for(int i=start;i<end;i++){
        for(int j=0;j<k;j++){
            int b=*ids++;
            *out+++=weight*norm[i]*norm[b]*dot(x+i*d,x+b*d,d);
        }
    }
}
