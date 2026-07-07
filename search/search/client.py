# -*- coding: utf-8 -*-

import time, random
import grpc
import protos.hello_pb2
from protos.hello_pb2_grpc import HelloStub
import pickle
def run():
    with grpc.insecure_channel('[2001:da8:ff:212::12:8]:50051') as channel: # 连接服务器地址和端口
        stub = HelloStub(channel) # 获取到hello服务
        request = protos.hello_pb2.Request(data="Server") # 新建request请求数据
        response = stub.hi(request) # 调用hi方法
        print("Greeter client received: ", response.message) # 打印返回的信息
        file1 = open('query_result.txt', 'w')
        # ipList1 = pickle.load(open('unlabel.pkl', 'rb'))
        ipList2 = ["","-1.2.3.4"]  # 非法ip
        ipList3 = ["0.0.0.0", "8.8.8.8", "255.255.255.255","127.0.0.1","192.168.1.2","::"]
        ipList4 = ["101.6.30.212", "2402:f000:6:1e00::212"]
        # file1 = open('ipv6_nodes.csv', 'r')

        # line = file.readline()
        # tmp = []
        # cnt = 0
        # while line:
        #     cnt += 1
        #     tmp.append(line.strip())
        #     if cnt % 10000 == 0:
        #         request = protos.hello_pb2.queryIP(ipList=tmp)
        #         response = stub.query(request)
        #         for ipGeo in response.geoInfo:
        #             if ipGeo.lat == '':
        #                 continue
        #             file1.write(ipGeo.ip + '\t' + str(ipGeo.lat) + '\t' + str(ipGeo.lon) + '\n')
        #         tmp = []
        #     line = file.readline()

        request = protos.hello_pb2.queryIP(ipList=ipList4)
        response = stub.query(request)
        for ipGeo in response.geoInfo:
            if ipGeo.lat == '':
                continue
            print(ipGeo)
            file1.write(ipGeo.ip + '\t' + str(ipGeo.lat) + '\t' + str(ipGeo.lon) + '\n')

if __name__ == '__main__':
    run()
