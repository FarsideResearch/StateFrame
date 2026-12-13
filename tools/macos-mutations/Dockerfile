# Only the build uses Docker. No daemon, container or host volume at runtime.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build
RUN apt-get update && apt-get install -y --no-install-recommends busybox-static cpio kmod bubblewrap libseccomp2 xz-utils && \
    pkg=$(apt-cache depends linux-image-arm64 | awk '/Depends: linux-image-/{print $2;exit}') && \
    test -n "$pkg" && apt-get download "$pkg" && dpkg-deb -x "$pkg"_*.deb /kernel
COPY guest.sh /pack
COPY early-init /early-init
COPY init guest.py /rootfs/
COPY engine/ /rootfs/engine/
RUN --network=none bash /pack
FROM scratch
COPY --from=build /artifacts/ /
