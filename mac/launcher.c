/* Peluncur app. Tanpa -DUNMIX_DIR: app mandiri, semua ada di Contents/Resources. */
#include <Python.h>
#include <fcntl.h>
#include <libgen.h>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <unistd.h>
static void catat(const char *p) { int f; if (!isatty(1) && (f = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644)) >= 0) { dup2(f, 1); dup2(f, 2); } }
int main(int argc, char **argv) {
  char s[4096], t[4096]; const char *home = getenv("HOME");
  snprintf(t, sizeof t, "%s/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", home); setenv("PATH", t, 1);
#ifdef UNMIX_DIR
  setenv("UNMIX_SITE", UNMIX_DIR "/.venv/lib/python3.13/site-packages", 1);
  catat(UNMIX_DIR "/app.log"); snprintf(s, sizeof s, "%s/app.py", UNMIX_DIR);
#else
  char e[4096], r[4096]; uint32_t n = sizeof e; _NSGetExecutablePath(e, &n); realpath(e, r);
  char *c = dirname(dirname(r));   /* .../Contents */
  char res[4096]; snprintf(res, sizeof res, "%s/Resources", c);
  snprintf(t, sizeof t, "%s/py", res); setenv("PYTHONHOME", t, 1); unsetenv("PYTHONPATH");
  setenv("PYTHONNOUSERSITE", "1", 1); setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
  snprintf(t, sizeof t, "%s/Library/Caches/Unmix Suara", home); mkdir(t, 0755); setenv("NUMBA_CACHE_DIR", t, 1);
  snprintf(t, sizeof t, "%s/Library/Logs/Unmix Suara.log", home); catat(t);
  snprintf(s, sizeof s, "%s/app/%s", res, getenv("UNMIX_CLI") ? "unmix_cli.py" : "app.py");
#endif
  char **a = calloc(argc + 2, sizeof *a); a[0] = argv[0]; a[1] = s; for (int i = 1; i < argc; i++) a[i + 1] = argv[i];
  return Py_BytesMain(argc + 1, a);
}
