// Streaming word contexts with fixed memory. The dictionary comes only from the training prefix.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
using Clock=chrono::steady_clock;
constexpr unsigned N=32768,B=512,F=1<<21;
struct Edge{uint32_t key,count;};
struct Bucket{Edge a,b;};
struct Frame{uint32_t key;uint16_t winner,strength;};
static_assert(sizeof(Bucket)==16 && sizeof(Frame)==8);
unsigned mix32(unsigned v){
    v^=v>>16;v*=0x7feb352d;v^=v>>15;v*=0x846ca68b;return v^(v>>16);
}
struct Counts {
    vector<Bucket> table;
    Counts():table(N*B){}
    inline void add(unsigned a,unsigned b){
        auto& t=table[a*B+(mix32(b)&(B-1))];
        if(t.a.key==b){++t.a.count;return;}
        if(t.b.key==b){++t.b.count;return;}
        // Keep two candidates per bucket, cancelling a vote when both are occupied.
        if(!t.a.count)t.a={b,1};
        else if(!t.b.count)t.b={b,1};
        else{--t.a.count;--t.b.count;}
    }
};
struct Modes{
    vector<Frame> table;
    Modes():table(F){}
    inline void add(unsigned a,unsigned b,unsigned c){
        unsigned key=a*N+b;
        auto& t=table[mix32(key)&(F-1)];
        if(!t.strength)t={key,uint16_t(c),1};
        else if(t.key==key && t.winner==c)t.strength+=t.strength<65535;
        else --t.strength;
    }
    unsigned get(unsigned a,unsigned b)const{
        unsigned key=a*N+b;
        auto& t=table[mix32(key)&(F-1)];
        return t.key==key && t.strength?t.winner:0;
    }
};
// ASCII words, case folded. Stop at line endings so documents cannot leak into each other.
template<class Func> void scan(const string& file,uint64_t begin,uint64_t end,Func fn){
    ifstream in(file,ios::binary);
    in.exceptions(ios::badbit|ios::failbit);
    in.seekg(begin);
    vector<char> block(1<<20);
    string word;word.reserve(64);
    while(begin<end){
        auto len=min<uint64_t>(block.size(),end-begin);
        in.read(block.data(),len);
        for(size_t i=0;i<len;i++){
            unsigned c=uint8_t(block[i]);
            unsigned lower=c|32;
            if(lower>='a' && lower<='z'){if(word.size()<63)word+=char(lower);}
            else{
                if(!word.empty()){fn(word);word.clear();}
                if(c==10)fn(word);
            }
        }
        begin+=len;
    }
    if(!word.empty())fn(word);
}
struct Reader{
    unordered_map<string,unsigned> vocab;
    vector<string> names{""};
    vector<uint32_t> freq=vector<uint32_t>(N);
    Counts following,topic;
    Modes next,gap;
    uint64_t tokens=0,known=0,offset=0;
    void init(const string& file){
        unordered_map<string,int> count;
        scan(file,0,min<uint64_t>(fs::file_size(file),8<<20),[&](const string& w){if(!w.empty())count[w]++;});
        vector<pair<int,string>> order;
        for(auto& p:count)order.emplace_back(-p.second,p.first);
        sort(order.begin(),order.end());
        for(auto& p:order){
            if(names.size()==N)break;
            vocab.emplace(p.second,names.size());names.push_back(p.second);
        }
    }
    unsigned id(const string& w)const{
        auto it=vocab.find(w);return it==vocab.end()?0:it->second;
    }
    void train(const string& file,uint64_t end){
        unsigned a=0,b=0,n=0;
        array<unsigned,8> recent{};
        scan(file,offset,end,[&](const string& w){
            if(w.empty()){a=b=n=0;return;}
            unsigned c=id(w);tokens++;
            if(c){
                ++known;freq[c]++;
                if(b){
                    following.add(b,c);
                    if(a){next.add(a,b,c);gap.add(a,c,b);}
                }
                // The top 100 words are poor indicators of an article's subject.
                if(c>100){
                    for(unsigned j=1;j<=min(n,3u);j++){
                        unsigned other=recent[(n-j)&7];
                        if(c!=other){topic.add(c,other);topic.add(other,c);}
                    }
                    recent[n++&7]=c;
                }
            }
            a=b;b=c;
        });
        offset=end;
    }
    void report(const string& file){
        vector<unsigned> mode(N);
        for(unsigned a=1;a<names.size();a++){
            Edge best{};
            for(unsigned j=0;j<B;j++){
                auto& t=following.table[a*B+j];
                for(auto e:{t.a,t.b})if(e.count>best.count)best=e;
            }
            mode[a]=best.key;
        }
        auto prior=max_element(freq.begin(),freq.end())-freq.begin();
        uint64_t total=0,first=0,bi=0,tri=0,fill=0,open=0,content=0;
        unsigned a=0,b=0,d=0;
        scan(file,0,fs::file_size(file),[&](const string& w){
            if(w.empty()){a=b=d=0;return;}
            unsigned c=id(w);
            if(d>=3){
                total++;
                unsigned base=mode[a]?mode[a]:prior;
                unsigned pred=next.get(d-3,a);
                pred=pred?pred:base;
                auto middle=gap.get(a,c);if(!middle)middle=pred;
                first+=prior==b;bi+=base==b;tri+=pred==b;fill+=middle==b;
                if(b==0||b>100){open++;content+=middle==b;}
            }
            if(d==0)d=1;else if(d==1)d=2;else d=3+a;
            a=b;b=c;
        });
        cout<<" scored "<<total<<" prior "<<first<<" bigram "<<bi<<" next "<<tri<<" infill "<<fill<<" content "<<content<<"/"<<open<<endl;
    }
    template<class V> void io(const fs::path& file,V& table,bool save){
        auto size=table.size()*sizeof(table[0]);char* data=(char*)table.data();
        if(save){
            ofstream f(file,ios::binary);f.exceptions(ios::badbit|ios::failbit);
            f.write(data,size);f.close();
        }else{
            if(fs::file_size(file)!=size)throw runtime_error("table size mismatch");
            ifstream f(file,ios::binary);f.exceptions(ios::badbit|ios::failbit);
            f.read(data,size);
        }
    }
    void checkpoint(fs::path dir,bool save,const string& file){
        auto target=dir;
        if(save){
            dir+=".partial";
            if(fs::exists(target)||!fs::create_directory(dir))throw runtime_error("output exists");
            ofstream f(dir/"terms");f.exceptions(ios::badbit|ios::failbit);
            f<<offset<<' '<<tokens<<' '<<known<<' '<<fs::file_size(file)<<' '<<fs::last_write_time(file).time_since_epoch().count()<<'\n'<<fs::canonical(file).string()<<'\n';
            for(unsigned i=1;i<names.size();i++)f<<names[i]<<'\n';
            f.close();
        }else{
            ifstream f(dir/"terms");uint64_t bytes;long long mtime;string path;
            if(!(f>>offset>>tokens>>known>>bytes>>mtime))throw runtime_error("bad metadata");
            getline(f,path);getline(f,path);
            if(fs::canonical(file).string()!=path||bytes!=fs::file_size(file)||mtime!=fs::last_write_time(file).time_since_epoch().count())throw runtime_error("training source changed");
            string w;while(f>>w){if(names.size()>=N)throw runtime_error("bad vocab");vocab[w]=names.size();names.push_back(w);}
        }
        io(dir/"freq",freq,save);io(dir/"following",following.table,save);io(dir/"topic",topic.table,save);
        io(dir/"next",next.table,save);io(dir/"gap",gap.table,save);
        if(save)fs::rename(dir,target);
    }
};
int main(int argc,char**argv){
    if(argc!=6)return 2;
    auto start=Clock::now();
    auto elapsed=[&]{return chrono::duration<double>(Clock::now()-start).count();};
    Reader r;
    string file=argv[1];
    if(string(argv[3])=="-")r.init(file);else r.checkpoint(argv[3],false,file);
    uint64_t end=min<uint64_t>(stoull(argv[5])<<20,fs::file_size(file));
    if(end<=r.offset)return 3;
    cout<<"loaded "<<r.names.size()-1<<" words at "<<r.offset<<" seconds "<<elapsed()<<endl;
    while(r.offset<end){
        uint64_t stop=min<uint64_t>(r.offset?2*r.offset:8<<20,end);
        if(stop<fs::file_size(file)){
            ifstream f(file);f.seekg(stop);string line;getline(f,line);
            stop=f.eof()?fs::file_size(file):uint64_t(f.tellg());
        }
        auto prev=r.tokens;double t=elapsed();r.train(file,stop);
        cout<<"bytes "<<stop<<" tokens "<<r.tokens<<" known "<<r.known<<" rate "<<(r.tokens-prev)/(elapsed()-t)<<" elapsed "<<elapsed();
        r.report(argv[2]);
    }
    r.checkpoint(argv[4],true,file);cout<<"saved "<<argv[4]<<" elapsed "<<elapsed()<<endl;
}
