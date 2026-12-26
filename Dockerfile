FROM ubuntu:22.04

# Prevent interactive prompts (e.g., tzdata) during build
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get -y update
# Use HTTPS: some networks cut off certain packages (e.g., g++-11) over HTTP
RUN apt-get -y install ca-certificates
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list
RUN apt-get -y update
RUN apt-get -y install cmake g++ git make libgtest-dev python3-matplotlib python3-pandas scons wget
RUN git config --global --add safe.directory "*"
