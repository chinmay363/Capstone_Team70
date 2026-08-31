FROM ubuntu:bionic

ENV DEBIAN_FRONTEND=noninteractive
ENV GIT_SSL_NO_VERIFY=true

RUN apt-get update && apt-get install -y \
      g++-7 g++ curl unzip git sudo ca-certificates bison flex \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /openabe

RUN curl -L -o openabe.zip --insecure \
      https://github.com/zeutro/openabe/archive/refs/tags/v1.0.zip \
    && unzip openabe.zip \
    && mv openabe-1.0/* . \
    && rm -rf openabe-1.0 openabe.zip

RUN bash -c "./deps/install_pkgs.sh"

RUN find deps -name "download_*.sh" -exec sed -i 's/\bwget\b/wget --no-check-certificate/g' {} +

RUN mkdir -p bin && ln -sf "$(which bison)" bin/bison && ln -sf "$(which flex)" bin/flex

RUN sed -i 's/%define api\.parser\.class {Parser}/%define parser_class_name {Parser}/' src/zparser.yy

RUN bash -c ". ./env && make -C deps"

RUN bash -c ". ./env && make -C src && make -C cli && make test"

RUN bash -c ". ./env && make install SHELL=/bin/bash"

RUN ldconfig

WORKDIR /workspace