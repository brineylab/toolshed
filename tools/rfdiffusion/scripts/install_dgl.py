"""Install DGL's official conda package, whose wheel index is no longer served."""
import bz2
import hashlib
import io
import sysconfig
import tarfile
import urllib.request

url = "https://conda.anaconda.org/dglteam/label/cu116/linux-64/dgl-1.0.2.cu116-py39_0.tar.bz2"
digest = "d8446beab4b442c04d339655a151bc2e20f85d6389fb95cbd92406a36441457e"
data = urllib.request.urlopen(url).read()
assert hashlib.sha256(data).hexdigest() == digest
purelib = sysconfig.get_paths()["purelib"]
with tarfile.open(fileobj=io.BytesIO(bz2.decompress(data))) as archive:
    members = [
        member
        for member in archive.getmembers()
        if member.name.startswith(
            (
                "lib/python3.9/site-packages/dgl/",
                "lib/python3.9/site-packages/dgl-1.0.2+cu116-py3.9.egg-info/",
            )
        )
        or member.name == "info/licenses/LICENSE0.txt"
    ]
    assert any(member.name.endswith("site-packages/dgl/__init__.py") for member in members)
    for member in members:
        member.name = (
            member.name.split("/", 3)[-1]
            if member.name.startswith("lib/")
            else "dgl-1.0.2.dist-info/LICENSE"
        )
        archive.extract(member, purelib)
print(f"Installed verified {url.rsplit('/', 1)[-1]} in {purelib}")
