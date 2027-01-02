// CPU model predictive control for the local sim.py T-block simulator, never a hardware driver.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
struct Vec {
    double x,y;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y};}
    Vec operator*(double s) const {return {x*s,y*s};}
    double len() const {return std::sqrt(x*x+y*y);}
    Vec clip(double a) const {return {std::clamp(x,-a,a),std::clamp(y,-a,a)};}
};
struct Body {Vec p,c; double t;};
struct Hit {Vec normal, point; double d;};
Hit box(Vec p, double cy, double hx,double hy){
    Vec r=p-Vec{0,cy};
    Vec h={std::clamp(r.x,-hx,hx),std::clamp(r.y,-hy,hy)};
    Vec v=r-h;
    double d=v.len();
    if(d>1e-9)return {v*(1/d),h+Vec{0,cy},d};
    double x=hx-std::abs(r.x),y=hy-std::abs(r.y);
    Vec n=x<=y? Vec{r.x>=0?1.:-1.,0}:Vec{0,r.y>=0?1.:-1.};
    return {n,p+n*std::min(x,y),-std::min(x,y)};
}
double wrap(double t){return std::atan2(std::sin(t),std::cos(t));}
void step(Body& b,Vec u){
    for(int j=0;j<2;++j){
        b.p=(b.p+u*.01).clip(.94);
        Vec r=b.p-b.c;
        if(std::abs(r.x)>.42 || std::abs(r.y)>.42)continue;
        double x=std::cos(b.t),y=std::sin(b.t);
        Vec l={r.x*x+r.y*y,r.y*x-r.x*y};
        auto a=box(l,.10286,.24,.06), d=box(l,-.13714,.06,.18);
        auto hit=a.d<=d.d?a:d;
        double pen=.0586-hit.d;
        if(pen<=0)continue;
        Vec n=hit.normal*-1;
        double cross=hit.point.x*n.y-hit.point.y*n.x;
        double amount=pen/(1+cross*cross/.025);
        Vec move=Vec{x*n.x-y*n.y,y*n.x+x*n.y}*amount;
        b.c=(b.c+move).clip(.78);
        b.t+=amount*cross/.025;
        // Recompute contact after rotation, including any penetration at the wall.
        r=b.p-b.c;
        x=std::cos(b.t);y=std::sin(b.t);
        l={r.x*x+r.y*y,r.y*x-r.x*y};
        a=box(l,.10286,.24,.06);d=box(l,-.13714,.06,.18);
        hit=a.d<=d.d?a:d;
        n=hit.normal;
        b.p=(b.p+Vec{x*n.x-y*n.y,y*n.x+x*n.y}*std::max(0.,.0586-hit.d)).clip(.94);
    }
}
constexpr int N=5;
using Plan=std::array<Vec,N>;
struct Trial { Plan actions; double cost; };
double value(Body b,Vec goal,double angle,const Plan& a){
    double cost=0;
    for(int i=0;i<N;i++){
        for(int k=0;k<10;k++)step(b,a[i]);
        double dist=(b.c-goal).len(),rot=std::abs(wrap(b.t-angle));
        double reach=std::max(0.,(b.p-b.c).len()-.22);
        cost+=(i==4?2.:.26)*(dist+.24*rot+.15*reach);
        if(dist<.078125 && rot<M_PI/9)return cost-3.+.2*i;
    }
    return cost;
}
}
extern "C" void simulate_step(double* state,const double* action){
    Body b={{state[0],state[1]},{state[2],state[3]},state[4]};
    step(b,Vec{action[0],action[1]}.clip(1));
    state[0]=b.p.x;state[1]=b.p.y;state[2]=b.c.x;state[3]=b.c.y;state[4]=wrap(b.t);
}
extern "C" void plan_step(const double* state,const double* target,double* plan,
                         const double* factor, unsigned seed){
    Body b={{state[0],state[1]},{state[2],state[3]},state[4]};
    Vec goal={target[0],target[1]};
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise;
    Plan mean,sd;
    for(int k=0;k<N;k++){mean[k]={plan[2*k],plan[2*k+1]};sd[k]={.85,.85};}
    constexpr int count=96,elite=10;
    std::array<Trial,count> pool;
    Trial best={mean,value(b,goal,target[2],mean)};
    for(int iter=0;iter<3;iter++){
        for(int i=0;i<count;i++){
            double z[10]={};
            for(double& e:z)e=noise(rng);
            Plan a=mean;
            for(int j=0;j<10;j++){
                double delta=0;
                for(int k=0;k<=j;k++)delta+=factor[10*j+k]*z[k];
                auto& v=j%2?a[j/2].y:a[j/2].x;
                v=std::clamp(v+(j%2?sd[j/2].y:sd[j/2].x)*delta,-1.,1.);
            }
            if(i==0)a=best.actions;
            if(i==1)a=mean;
            if(i==2)a.fill(((b.c-b.p)*5).clip(1));
            pool[i]={a,value(b,goal,target[2],a)};
            if(pool[i].cost<best.cost)best=pool[i];
        }
        std::partial_sort(pool.begin(),pool.begin()+elite,pool.end(),[](const Trial& a,const Trial& b){return a.cost<b.cost;});
        for(int k=0;k<N;k++){
            Vec sum={0,0},sq={0,0};
            for(int j=0;j<elite;j++){
                Vec v=pool[j].actions[k];
                sum=sum+v;sq=sq+Vec{v.x*v.x,v.y*v.y};
            }
            Vec mu=sum*(1./elite);
            mean[k]=mu;
            sd[k]={std::sqrt(std::max(.0064,sq.x/elite-mu.x*mu.x)),std::sqrt(std::max(.0064,sq.y/elite-mu.y*mu.y))};
        }
    }
    for(int k=0;k<N;k++){plan[2*k]=best.actions[k].x;plan[2*k+1]=best.actions[k].y;}
}
