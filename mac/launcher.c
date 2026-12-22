#include <Python.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <unistd.h>
int main(int argc,char**argv){
  char d[1024],s[1200],l[1200],p[4096],q[1200]; snprintf(d,sizeof d,"%s",UNMIX_DIR);
  snprintf(p,sizeof p,"%s/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",getenv("HOME")); setenv("PATH",p,1);
  snprintf(q,sizeof q,"%s/.venv/lib/python3.13/site-packages",d); setenv("UNMIX_SITE",q,1);
  if(!isatty(1)){ snprintf(l,sizeof l,"%s/app.log",d); int f=open(l,O_WRONLY|O_CREAT|O_APPEND,0644); if(f>=0){dup2(f,1);dup2(f,2);} }
  snprintf(s,sizeof s,"%s/app.py",d);
  char**a=calloc(argc+2,sizeof*a); a[0]=argv[0]; a[1]=s; for(int i=1;i<argc;i++)a[i+1]=argv[i];
  return Py_BytesMain(argc+1,a);
}
