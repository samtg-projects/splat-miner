// splat-look: a small CPU renderer for 3D Gaussian splat PLYs (SH degree 0 to 3). No GPU, 4 threads.
// Build: g++ -O3 -march=native -ffast-math -pthread -o splat-look splat-look.cpp
// Still: ./splat-look splat.ply out.ppm W H fov ex ey ez yaw pitch nviews yawstep
//        degrees; y is down; yaw 0 looks along +z, positive yaw turns right, negative pitch looks down.
//        nviews are drawn side by side in one PPM, yaw stepping by yawstep.
// Path:  ./splat-look splat.ply 'f%04d.ppm' W H fov 0 0 0 0 0 0 0 path.txt
//        one frame per line of path.txt ("ex ey ez yaw pitch"); the PLY is loaded once.
#include <bits/stdc++.h>
#include <thread>
using namespace std; typedef float F;
struct G{F x,y,z,a,c[6],sh[48];};
int main(int n,char**v){ ifstream f(v[1],ios::binary); string l; map<string,int> P; long N=0; int k=0;
 while(getline(f,l)&&l!="end_header"){ stringstream s(l); string a,b,c; s>>a>>b>>c; if(a=="element"&&b=="vertex")N=stol(c); if(a=="property"){ if(b!="float"){cerr<<"type "<<b;return 1;} P[c]=k++; } }
 vector<G> g(N); vector<F> r(k); vector<F> buf((size_t)k*65536); int nr=0; while(P.count("f_rest_"+to_string(nr)))nr++; int nb=nr/3;
 auto id=[&](string s){return P.at(s);}; int ix=id("x"),iy=id("y"),iz=id("z"),io=id("opacity"),s0=id("scale_0"),s1=id("scale_1"),s2=id("scale_2"),q0=id("rot_0"),q1=id("rot_1"),q2=id("rot_2"),q3=id("rot_3");
 int dc[3]={id("f_dc_0"),id("f_dc_1"),id("f_dc_2")}; vector<int> fr(nr); for(int i=0;i<nr;i++)fr[i]=id("f_rest_"+to_string(i));
 for(long i=0;i<N;){ long m=min<long>(65536,N-i); f.read((char*)buf.data(),m*k*4); for(long j=0;j<m;j++,i++){ F*p=&buf[j*k]; G&o=g[i]; o.x=p[ix];o.y=p[iy];o.z=p[iz];o.a=1/(1+exp(-p[io]));
  F w=p[q0],x=p[q1],y=p[q2],z=p[q3],q=sqrt(w*w+x*x+y*y+z*z)+1e-12f; w/=q;x/=q;y/=q;z/=q;
  F R[9]={1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)};
  F S[3]={exp(2*p[s0]),exp(2*p[s1]),exp(2*p[s2])}; auto C=[&](int a,int b){F t=0;for(int e=0;e<3;e++)t+=R[a*3+e]*R[b*3+e]*S[e];return t;};
  o.c[0]=C(0,0);o.c[1]=C(0,1);o.c[2]=C(0,2);o.c[3]=C(1,1);o.c[4]=C(1,2);o.c[5]=C(2,2);
  memset(o.sh,0,sizeof o.sh); for(int c=0;c<3;c++){o.sh[c*16]=p[dc[c]]; for(int b=0;b<nb&&b<15;b++)o.sh[c*16+1+b]=p[fr[c*nb+b]];} } }
 int W=atoi(v[3]),H=atoi(v[4]); F fov=atof(v[5])*M_PI/180,E[3]={(F)atof(v[6]),(F)atof(v[7]),(F)atof(v[8])},y0=atof(v[9]),pt=atof(v[10])*M_PI/180; int V=atoi(v[11]); F ys=atof(v[12]); F fl=W/2/tan(fov/2);
 vector<F> PE,PY,PP; if(n>13){ ifstream pf(v[13]); F a,b,c,d,e; while(pf>>a>>b>>c>>d>>e){PE.insert(PE.end(),{a,b,c});PY.push_back(d);PP.push_back(e*M_PI/180);} V=PY.size(); }
 else for(int i=0;i<V;i++){PE.insert(PE.end(),{E[0],E[1],E[2]});PY.push_back(y0+i*ys);PP.push_back(pt);}
 vector<unsigned char> out((size_t)W*V*H*3); vector<thread> T;
 atomic<int> nx{0}; for(int t=0;t<4;t++)T.emplace_back([&]{ for(int vi;(vi=nx++)<V;){ F a=PY[vi]*M_PI/180,pt=PP[vi]; const F*E=&PE[vi*3];
  F fw[3]={sin(a)*cos(pt),-sin(pt),cos(a)*cos(pt)},rt[3]={cos(a),0,-sin(a)},dn[3]={fw[1]*rt[2]-fw[2]*rt[1],fw[2]*rt[0]-fw[0]*rt[2],fw[0]*rt[1]-fw[1]*rt[0]}; const F*M[3]={rt,dn,fw};
  vector<pair<F,int>> o; for(long i=0;i<N;i++){F z=(g[i].x-E[0])*fw[0]+(g[i].y-E[1])*fw[1]+(g[i].z-E[2])*fw[2]; if(z>0.1f&&g[i].a>0.01f)o.push_back({z,(int)i});} sort(o.begin(),o.end());
  vector<F> im(W*H*3,0),tr(W*H,1);
  for(auto&pr:o){ G&s=g[pr.second]; F z=pr.first,d[3]={s.x-E[0],s.y-E[1],s.z-E[2]}; F X=d[0]*rt[0]+d[1]*rt[1]+d[2]*rt[2],Y=d[0]*dn[0]+d[1]*dn[1]+d[2]*dn[2]; F u=fl*X/z+W/2.f,w=fl*Y/z+H/2.f; if(fabs(X/z)>3||fabs(Y/z)>3)continue;
   F Cm[3][3]={{s.c[0],s.c[1],s.c[2]},{s.c[1],s.c[3],s.c[4]},{s.c[2],s.c[4],s.c[5]}},J[2][3]; for(int e=0;e<3;e++){J[0][e]=fl/z*(M[0][e]-X/z*M[2][e]);J[1][e]=fl/z*(M[1][e]-Y/z*M[2][e]);}
   F A=0,B=0,D=0; for(int p=0;p<3;p++)for(int q=0;q<3;q++){A+=J[0][p]*Cm[p][q]*J[0][q];B+=J[0][p]*Cm[p][q]*J[1][q];D+=J[1][p]*Cm[p][q]*J[1][q];} A+=.1f;D+=.1f; F det=A*D-B*B; if(!(det>0))continue;
   F rx=3*sqrt(A),ry=3*sqrt(D); int x0=max(0,(int)floor(u-rx)),x1=min(W-1,(int)ceil(u+rx)),yy0=max(0,(int)floor(w-ry)),yy1=min(H-1,(int)ceil(w+ry)); if(x0>x1||yy0>yy1)continue;
   F q=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]),x=d[0]/q,y=d[1]/q,zz=d[2]/q; F Y_[16]={.28209479f,-.48860251f*y,.48860251f*zz,-.48860251f*x,1.09254843f*x*y,-1.09254843f*y*zz,.31539157f*(3*zz*zz-1),-1.09254843f*x*zz,.54627422f*(x*x-y*y),-.59004359f*y*(3*x*x-y*y),2.89061144f*x*y*zz,-.45704580f*y*(5*zz*zz-1),.37317633f*zz*(5*zz*zz-3),-.45704580f*x*(5*zz*zz-1),1.44530572f*zz*(x*x-y*y),-.59004359f*x*(x*x-3*y*y)};
   F c[3]; for(int e=0;e<3;e++){c[e]=.5f;for(int b=0;b<16;b++)c[e]+=Y_[b]*s.sh[e*16+b];c[e]=max(0.f,c[e]);}
   F ia=D/det,ib=-B/det,id_=A/det; for(int py=yy0;py<=yy1;py++)for(int px=x0;px<=x1;px++){F&t=tr[py*W+px]; if(t<.004f)continue; F dx=px+.5f-u,dy=py+.5f-w,e=ia*dx*dx+2*ib*dx*dy+id_*dy*dy; if(e>9)continue; F al=s.a*exp(-.5f*e)*t; F*o_=&im[(py*W+px)*3]; for(int h=0;h<3;h++)o_[h]+=al*c[h]; t-=al;} }
  for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int c=0;c<3;c++)out[((size_t)y*W*V+vi*W+x)*3+c]=(unsigned char)(255*min(1.f,im[(y*W+x)*3+c])); } });
 for(auto&t:T)t.join();
 if(n>13){ for(int vi=0;vi<V;vi++){ char fn[4096]; snprintf(fn,sizeof fn,v[2],vi); ofstream O(fn,ios::binary); O<<"P6\n"<<W<<" "<<H<<"\n255\n"; for(int y=0;y<H;y++)O.write((char*)&out[((size_t)y*W*V+vi*W)*3],W*3); } return 0; }
 ofstream O(v[2],ios::binary); O<<"P6\n"<<W*V<<" "<<H<<"\n255\n"; O.write((char*)out.data(),out.size()); }
