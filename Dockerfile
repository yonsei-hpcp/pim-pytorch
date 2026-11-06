FROM ubuntu:26.04

RUN apt-get -y update
RUN apt-get -y install cmake g++ git make libgtest-dev scons wget
RUN git config --global --add safe.directory "*"
