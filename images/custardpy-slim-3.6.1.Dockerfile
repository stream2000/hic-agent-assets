# syntax=docker/dockerfile:1
# Build for linux/amd64. Copy the installed packages from the pinned upstream
# image so transitive dependencies, compiled extensions and BLAS stay pinned.
FROM docker.io/rnakato/custardpy@sha256:67ad649ddc53a47d27addbb3ca2e4709cb5751a3437fcc816578d8f65fb35a32 AS upstream
RUN /opt/micromamba/bin/python - /slim <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from packaging.requirements import Requirement

root = Path(sys.argv[1])
prefix = Path('/opt/micromamba')
copied = set()


def copy(source):
    source = Path(source)
    source = source.parent.resolve() / source.name
    if source in copied or not os.path.lexists(source):
        return
    copied.add(source)
    target = root / source.relative_to('/')
    if source.is_dir() and not source.is_symlink():
        for child in sorted(source.iterdir()):
            copy(child)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        link = os.readlink(source)
        if not target.is_symlink():
            target.symlink_to(link)
        if source.is_file():
            copy(source.parent / link)
    elif not target.is_file():
        shutil.copy2(source, target)


def conda_closure(env, names):
    records = {}
    for path in sorted((env / 'conda-meta').glob('*.json')):
        record = json.loads(path.read_text())
        records[record['name']] = path, record
    visited = set()
    while names:
        name = names.pop()
        if name in visited or name.startswith('__'):
            continue
        visited.add(name)
        path, record = records[name]
        copy(path)
        for file in record['files']:
            copy(env / file)
        names.extend(dep.split()[0] for dep in record['depends'])


# Include both Conda's native dependency closure and the Python distributions
# that upstream installed with pip, keeping the bytes of the active installation.
python_packages = '''
    bioframe cooler coolpuppy cooltools custardpy h5py hictkpy matplotlib
    multiprocess numpy pandas pyarrow pybedtools pyBigWig pyfaidx PyYAML
    scikit-image scipy setuptools
'''.split()
conda_closure(prefix, '''
    python bioframe cooler coolpuppy cooltools h5py matplotlib-base multiprocess
    numpy pandas pyarrow pyfaidx pyyaml scikit-image scipy setuptools
'''.split())
seen = set()
while python_packages:
    dist = metadata.distribution(python_packages.pop())
    if dist.name in seen:
        continue
    seen.add(dist.name)
    for file in dist.files or ():
        copy(dist.locate_file(file))
    for requirement in map(Requirement, dist.requires or ()):
        if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
            python_packages.append(requirement.name)

# System packages supply the shell commands, Java and R. Debian's package
# lists include directories shared with other packages. Copy only their files.
system = '''
    bash dash coreutils debianutils findutils gawk grep gzip sed
    locales libblas3 liblapack3 openjdk-17-jre-headless r-base-core r-cran-lattice
    ca-certificates fontconfig fonts-dejavu-core libgl1
'''.split()
depends = subprocess.check_output([
    'apt-cache', 'depends', '--recurse', '--installed', '--no-recommends', '--no-suggests',
    '--no-conflicts', '--no-breaks', '--no-replaces', '--no-enhances', *system,
], text=True)
packages = [line for line in depends.splitlines() if line and line[0].isalnum()]
for package in sorted(set(packages)):
    for file in subprocess.check_output(['dpkg-query', '-L', package], text=True).splitlines():
        if Path(file).is_file() or Path(file).is_symlink():
            copy(file)

for path in '''
    /usr/lib64/ld-linux-x86-64.so.2
    /usr/bin/sh /usr/bin/awk /etc/alternatives/awk /usr/bin/java /etc/alternatives/java
    /usr/lib/x86_64-linux-gnu/libblas.so.3 /usr/lib/x86_64-linux-gnu/liblapack.so.3
    /etc/os-release /etc/R /etc/fonts /etc/java-17-openjdk /etc/ssl/certs
    /usr/lib/locale /usr/share/zoneinfo /usr/share/R
    /opt/bedtools2/bin/bedtools /opt/juicer/juicer_tools.1.22.01.jar
    /opt/micromamba/envs/hictk
    /opt/scripts_juicer/classifyCompartment.py
    /opt/micromamba/bin/custardpy_clustering_boundary /opt/micromamba/bin/DEG_boundary_analysis
'''.split():
    copy(path)

for path in ("/bin", "/lib", "/lib64", "/sbin"):
    copy(path)

(root / 'usr/local/bin').mkdir(parents=True, exist_ok=True)
(root / 'usr/local/bin/hictk').unlink(missing_ok=True)
(root / 'usr/local/bin/hictk').symlink_to(prefix / 'envs/hictk/bin/hictk')
(root / 'etc/localtime').unlink(missing_ok=True)
(root / 'etc/localtime').symlink_to('/usr/share/zoneinfo/Etc/UTC')

r_library = Path('/usr/local/lib/R/site-library')
for package in 'edgeR limma locfit statmod jsonlite'.split():
    copy(r_library / package)

# ReplicateQC has two editable installs and calls the shipped method scripts.
qc = Path('/opt/3DChromatin_ReplicateQC')
copy(prefix / 'envs/ReplicateQC')
for path in '3DChromatin_ReplicateQC 3DChromatin_ReplicateQC.egg-info configuration_files wrappers'.split():
    copy(qc / path)
for path in '''
    __init__.py
    HiC-spector/run_reproducibility_v2.py
    genomedisco/__init__.py genomedisco/genomedisco genomedisco/genomedisco.egg-info
'''.split():
    copy(qc / 'software' / path)

# Apptainer injects the host's NVIDIA driver when a recipe requests a GPU.
# Retain the toolkit's shared runtime libraries used by Juicer's JNI loader.
for path in Path('/usr/local/cuda-11.0/targets/x86_64-linux/lib').glob('libcudart.so*'):
    copy(path)

for name in ('dev', 'home', 'proc', 'root', 'run', 'sys', 'tmp', 'var/tmp'):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    if name.endswith('tmp'):
        directory.chmod(0o1777)
(root / 'etc/passwd').write_text('root:x:0:0:root:/root:/bin/bash\nnobody:x:65534:65534:nobody:/:/usr/sbin/nologin\n')
(root / 'etc/group').write_text('root:x:0:\nnogroup:x:65534:\n')
(root / 'etc/nsswitch.conf').write_text('passwd: files\ngroup: files\nhosts: files dns\n')
PY

FROM scratch
COPY --from=upstream /slim/ /
ENV PATH=/opt/micromamba/bin:/opt/bedtools2/bin:/usr/local/bin:/usr/bin:/bin
ENV LANG=C.UTF-8
ENV LD_LIBRARY_PATH=/usr/local/cuda-11.0/targets/x86_64-linux/lib
CMD ["/bin/bash"]
