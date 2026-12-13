#!/bin/bash
# Assemble only the userland needed by StateFrame's Linux mutation supervisor.
set -euo pipefail
root=/rootfs
mkdir -p /artifacts "$root"/{dev,sys,proc,etc,root,run,tmp,bin,lib,usr/bin,usr/local/bin,usr/local/lib,modules}
chmod 1777 "$root/tmp"
cp /kernel/boot/vmlinuz-* /artifacts/Image
cp /usr/bin/busybox /bin/bash "$root/bin"
for applet in sh mkdir mount insmod sleep uname grep sed cat; do
    ln -s busybox "$root/bin/$applet"
done
cp /usr/bin/bwrap "$root/usr/bin/"
cp /usr/local/bin/python3.12 "$root/usr/local/bin/"
cp -a /usr/local/lib/python3.12 "$root/usr/local/lib/"
cp -a /usr/local/lib/libpython3.12.so* "$root/usr/local/lib/"
cp /etc/ld.so.cache "$root/etc/"
printf 'root:x:0:0:root:/root:/bin/sh\nsf:x:1000:1000:sf:/tmp:/bin/sh\n' > "$root/etc/passwd"
printf 'root:x:0:\nsf:x:1000:\n' > "$root/etc/group"
# Keep actual paths as reported by the dynamic loader, including the ELF interpreter.
# The verified initrd fixes both Python and its libraries. Capture the exact
# interpreter set once while assembling it. The guest still verifies every path.
ldd /usr/local/bin/python3.12 /usr/local/lib/python3.12/lib-dynload/*.so > "$root/guest.ldd"
{ ldd /usr/bin/bwrap /bin/bash; cat "$root/guest.ldd"; } |
    awk '$2 == "=>" && $3 ~ /^\// {print $3}' | sort -u |
    while read -r lib; do cp -L --parents "$lib" "$root"; done
cp -L /lib/ld-linux-aarch64.so.1 "$root/lib/"
cp -L --parents /lib/aarch64-linux-gnu/libseccomp.so.2 "$root/"
for name in vsock vmw_vsock_virtio_transport_common vmw_vsock_virtio_transport virtio-rng; do
    module=$(find /kernel/usr/lib/modules -name "$name.ko.xz" -print -quit)
    test -n "$module"
    xz -dc "$module" > "$root/modules/$name.ko"
done
chmod 755 "$root/init"
chmod -R a+rX "$root/engine"
chmod 644 "$root/guest.py"
# bubblewrap needs a real mount as / for pivot_root, not Linux's initial rootfs.
mkdir -p /early/{bin,system}
cp /usr/bin/busybox /early/bin/
cp /early-init /early/init
chmod 755 /early/init
cd "$root"
find . -path ./usr/local/lib/python3.12/site-packages -prune -o -print0 |
    cpio --quiet -o -0 --format=newc --owner=0:0 > /early/root.cpio
cd /early
# The local image is never shipped. Avoid inflating the archive on every boot.
find . -print0 | cpio --quiet -o -0 --format=newc --owner=0:0 > /artifacts/initrd
test "$(stat --format=%s /artifacts/initrd)" -le $((192 << 20))
