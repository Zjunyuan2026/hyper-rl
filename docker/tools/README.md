# Docker Buildx ARM64

The Buildx binary is not included in this lightweight source branch. Only image
builders need it; running training inside an existing container does not.
The recorded version is v0.19.3 for Linux ARM64, used with Docker 27.2.0.

Upstream: [Buildx v0.19.3](https://github.com/docker/buildx/releases/tag/v0.19.3) (Apache-2.0).

Download the matching binary from the upstream release and check SHA256SUMS before installation. Install as ~/.docker/cli-plugins/docker-buildx with mode 755, then run docker buildx version.
