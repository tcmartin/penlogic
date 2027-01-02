// Monotone alignment followed by mistake-driven learning of context-to-chunk votes.
// Each training run builds a new vocabulary and feature space without a shared parameter array.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Label=uint16_t;
struct Pair {string x;vector<int> y; vector<Label> path;};
Label chunk(const vector<int>& y,int i,int n){
    return n==0?0:n==1?y[i]:256*y[i]+y[i+1];
}
using Costs=vector<unordered_map<int,double>>;
void align_row(Pair& p,const Costs& cost){
    int n=p.x.size(),m=p.y.size();
    double dp[65][129]; unsigned char prev[65][129];
    dp[0][0]=0;
    for(int i=1;i<=n;i++){
        auto& row=cost[(uint8_t)p.x[i-1]];
        for(int j=max(0,m-2*(n-i));j<=min(m,2*i);j++){
            double best=1e100;
            for(int l=max(0,j-2*(i-1));l<=min(j,2);l++){
                auto label=chunk(p.y,j-l,l);
                auto it=row.find(label);
                double v=dp[i-1][j-l]+(it==row.end()?(l==1?8.:l==0?10.:18.):it->second);
                if(v<best){best=v;prev[i][j]=l;}
            }
            dp[i][j]=best;
        }
    }
    p.path.resize(n);
    for(int i=n,j=m;i;i--){
        int l=prev[i][j];
        j-=l;p.path[i-1]=chunk(p.y,j,l);
    }
}
struct Vote { Label label;int w=0;int last=0;int64_t area=0; };
using Row=vector<Vote>;
struct Sample {int begin,end;Label label;};
struct Model{
    unordered_map<uint64_t,int> index;
    vector<Row> rows;
    vector<int> features;
    vector<Sample> samples;
    void add(Pair& p){
        string x="^"+p.x+"$";
        for(int i=1;i+1<int(x.size());i++){
            int start=features.size();
            for(int left=0;left<=min(4,i);left++){
                uint64_t key=left+1;
                for(int j=i-left;j<=min({i+4,i-left+5,int(x.size())-1});j++){
                    key=(key<<8)|(uint8_t)x[j];
                    if(j<i)continue;
                    auto r=index.emplace(key,int(rows.size()));
                    if(r.second)rows.emplace_back();
                    features.push_back(r.first->second);
                }
            }
            samples.push_back({start,int(features.size()),p.path[i-1]});
        }
    }
    static void bump(Row& row,Label label,int t,int delta){
        for(auto& v:row)if(v.label==label){
            v.area+=int64_t(t-v.last)*v.w;v.last=t;v.w+=delta;return;
        }
        row.push_back({label,delta,t,0});
    }
    void train(int epochs){
        vector<int> order(samples.size());
        for(int i=0;i<int(samples.size());i++)order[i]=i;
        vector<int> scores(65536),seen(65536,-1);
        vector<Label> active;
        mt19937 rng(71845);
        int t=0;
        for(int e=0;e<epochs;e++){
            shuffle(order.begin(),order.end(),rng);
            int errors=0;
            for(int idx:order){
                auto s=samples[idx];
                active.clear();
                for(int j=s.begin;j<s.end;j++)for(auto& v:rows[features[j]]){
                    if(seen[v.label]!=t){active.push_back(v.label);seen[v.label]=t;scores[v.label]=0;}
                    scores[v.label]+=v.w;
                }
                Label pick=0;int best=0;
                for(Label k:active)if(scores[k]>best){best=scores[k];pick=k;}
                if(pick!=s.label){
                    errors++;
                    for(int j=s.begin;j<s.end;j++){
                        Row& row=rows[features[j]];
                        bump(row,pick,t,-1);bump(row,s.label,t,1);
                    }
                }
                t++;
            }
            cout<<"epoch "<<e+1<<" online errors "<<errors<<" of "<<order.size()<<endl;
        }
        for(auto& row:rows)for(auto& v:row){
            v.area+=int64_t(t-v.last)*v.w;
            v.w=lround(64.*v.area/t);
        }
    }
    template<class T>void writeval(ofstream& out,T x){out.write((char*)&x,sizeof x);}
    void save(const string& path,const vector<string>& names){
        ofstream out(path,ios::binary);out.exceptions(ios::badbit|ios::failbit);
        out.write("PLS1",4);
        writeval(out,(uint16_t)names.size());
        for(auto& s:names){writeval(out,(uint16_t)s.size());out<<s;}
        vector<pair<uint64_t,int>> sorted(index.begin(),index.end());
        sort(sorted.begin(),sorted.end());
        vector<pair<Label,int16_t>> vals;
        vector<pair<uint64_t,uint32_t>> positions;
        for(auto [key,id]:sorted){
            auto before=vals.size();
            for(auto v:rows[id])if(v.w)vals.emplace_back(v.label,clamp(v.w,-32767,32767));
            if(vals.size()>before)positions.emplace_back(key,before);
        }
        writeval(out,(uint32_t)positions.size());
        positions.emplace_back(0,vals.size());
        for(auto [key,loc]:positions){writeval(out,key);writeval(out,loc);}
        for(auto [label,w]:vals){writeval(out,label);writeval(out,w);}
        cout<<"stored contexts "<<positions.size()-1<<" bytes "<<out.tellp()<<endl;
        out.close();
    }
};
int main(int argc,char**argv){
    if(argc!=4||!ifstream(argv[1])||ifstream(argv[2]))return 2;
    ifstream in(argv[1]);string line;
    vector<Pair> pairs;vector<string> names{""};unordered_map<string,int> ids;
    int skipped=0;
    while(getline(in,line)){
        istringstream row(line);Pair p;string token;row>>p.x;
        while(row>>token){
            if(token.size()>256)return 3;
            if(!ids.count(token)){ids[token]=names.size();names.push_back(token);}
            p.y.push_back(ids[token]);
        }
        if(names.size()>256||pairs.size()>=500000)return 3;
        if(p.x.empty()||p.x.size()>64||p.y.empty()||p.y.size()>2*p.x.size()||p.x.find_first_of("^$")!=string::npos){skipped++;continue;}
        pairs.push_back(move(p));
    }
    int epochs=stoi(argv[3]);
    if(pairs.empty()||epochs<1||epochs>20)return 4;
    cout<<"read "<<pairs.size()<<" skipped "<<skipped<<" tokens "<<names.size()-1<<endl;
    Costs cost(256);
    for(int iter=0;iter<6;iter++){
        Costs counts(256);int changed=0;
        for(auto& p:pairs){
            auto old=p.path;
            align_row(p,cost);
            changed+=old!=p.path;
            for(int i=0;i<int(p.x.size());i++)counts[(uint8_t)p.x[i]][p.path[i]]++;
        }
        for(auto& row:counts){
            double total=0;for(auto& t:row)total+=t.second;
            for(auto& t:row)t.second=-log((t.second+.1)/(total+1))+(t.first>255?3.:t.first==0?.6:0);
        }
        cost.swap(counts);
        cout<<"alignment "<<iter+1<<" changed "<<changed<<endl;
    }
    Model model;
    for(auto& p:pairs)model.add(p);
    cout<<"contexts "<<model.rows.size()<<endl;
    model.train(epochs);model.save(argv[2],names);
}
