FROM ubuntu:22.04

RUN apt-get -y update
#RUN apt upgrade -y
RUN apt-get -y install g++ git make libgtest-dev scons wget
RUN apt-get -y install cmake
RUN git config --global --add safe.directory "*"
