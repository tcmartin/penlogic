// Compile the online counts to sorted sparse associations and context keys.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
struct Edge{uint32_t key,count;};
struct Frame{uint32_t key;uint16_t winner,strength;};
constexpr unsigned N=32768, K=80;
template<class T>void load(fs::path path,vector<T>& x){
    if(fs::file_size(path)!=sizeof(T)*x.size())throw runtime_error("bad dimension");
    ifstream f(path,ios::binary);f.exceptions(ios::badbit|ios::failbit);
    f.read((char*)x.data(),sizeof(T)*x.size());
}
template<class T>void emit(ofstream& f,T v){f.write((char*)&v,sizeof v);}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    fs::path dir=argv[1],path=argv[2];
    if(fs::exists(path))return 3;
    vector<uint32_t> freq(N);
    load(dir/"freq",freq);
    ifstream words(dir/"terms");
    string name,source;uint64_t offset,tokens,known;
    words>>offset>>tokens>>known;
    getline(words,name);getline(words,source);
    string terms;
    while(words>>name)terms+=name+"\n";
    ofstream f(path,ios::binary);f.exceptions(ios::badbit|ios::failbit);
    f.write("PLR1",4);emit(f,uint32_t(terms.size()));emit(f,K);emit(f,tokens);f<<terms;
    f.write((char*)freq.data(),4*N);
    vector<vector<Edge>> back(N);
    auto write=[&](vector<Edge>& row,unsigned w,bool topic){
        // Compress counts on a log scale. Retain high-association features for semantic similarity.
        auto strength=[&](Edge e){
            double c=e.count;
            if(!topic)return c;
            double expected=6.*freq[w]*freq[e.key]/tokens;
            return sqrt(c)*log1p(c/(expected+0.07))/pow(freq[e.key]+50.,.15);
        };
        vector<pair<float,uint32_t>> ranks;
        for(auto e:row)ranks.emplace_back(strength(e),(e.key<<16)|uint32_t(round(log1p(e.count)*2048)));
        partial_sort(ranks.begin(),ranks.begin()+min<size_t>(K,ranks.size()),ranks.end(),greater<pair<float,uint32_t>>());
        for(unsigned i=0;i<K;i++)emit(f,i<ranks.size()?ranks[i].second:0u);
    };
    vector<Edge> row;
    for(int mode=0;mode<3;mode++){
        if(mode==1){
            for(unsigned w=0;w<N;w++)write(back[w],w,false);
            back.clear();continue;
        }
        ifstream file(dir/(mode?"topic":"following"),ios::binary);file.exceptions(ios::badbit|ios::failbit);
        Edge edges[1024];
        for(unsigned w=0;w<N;w++){
            row.clear();file.read((char*)edges,sizeof edges);
            for(auto e:edges)if(e.count){
                if(e.key>=N)throw runtime_error("invalid word");
                row.push_back(e);
                if(!mode)back[e.key].push_back({w,e.count});
            }
            write(row,w,mode!=0);
        }
    }
    for(auto key:{"next","gap"}){
        vector<Frame> table(1<<21);load(dir/key,table);
        table.erase(remove_if(table.begin(),table.end(),[](Frame x){return !x.strength;}),table.end());
        sort(table.begin(),table.end(),[](Frame a,Frame b){return a.key<b.key;});
        emit(f,uint32_t(table.size()));
        f.write((char*)table.data(),table.size()*8);
        cout<<key<<" contexts "<<table.size()<<endl;
    }
    cout<<"compiled bytes "<<f.tellp()<<endl;
    f.close();
}
