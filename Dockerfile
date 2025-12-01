FROM ubuntu:22.04

RUN apt update
RUN apt upgrade -y
RUN apt install -y g++ git make libgtest-dev scons wget
RUN git config --global --add safe.directory "*"
