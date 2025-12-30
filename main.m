
clear all %#ok<CLALL>
close all
clc
Data=xlsread('Block-Ramp.xlsx');
X=Data(:,1:end-1);
Y=Data(:,end);
DataNum = size(X,1);
InputNum = size(X,2);
OutputNum = size(Y,2);
MinX = min(X);
MaxX = max(X);
MinY = min(Y);
MaxY = max(Y);
XN = X;
YN = Y;
for ii = 1:InputNum
    XN(:,ii) = Normalize_Fcn(X(:,ii),MinX(ii),MaxX(ii));
end
for ii = 1:OutputNum
    YN(:,ii) = Normalize_Fcn(Y(:,ii),MinY(ii),MaxY(ii));
end
%% Test and Train Data
TrPercent = 70;
VPercent=0;
TrNum = round(DataNum * TrPercent / 100);
VaNum=round(DataNum * VPercent / 100);
R = randperm(DataNum);
% R = 1:NSamples;
trIndex = R(1 : TrNum);
vaIndex = R(1+TrNum : TrNum + VaNum);
tsIndex = R(1+TrNum + VaNum : end);
% TsNum = DataNum - TrNum;
% R = randperm(DataNum);
% trIndex = R(1 : TrNum);
% tsIndex = R(1+TrNum : end);
Xtr = XN(trIndex,:);
Ytr = YN(trIndex,:);
Xva= XN(vaIndex,:);
Yva=YN(vaIndex,:);
Xts = XN(tsIndex,:);
Yts = YN(tsIndex,:);
input = Xtr; 
target = Ytr;   
inputs=input'; 
targets=target'; 
% number of neurons
% H=2*N+1;
n =10;
% create a neural network
net = feedforwardnet(n);
% configure the neural network for this dataset
net = configure(net, inputs, targets);
% get the normal NN weights and bias
getwb(net);
IW = net.IW{1,1}; IW_Num = numel(IW);
LW = net.LW{2,1}; LW_Num = numel(LW);
b1 = net.b{1,1}; b1_Num = numel(b1);
b2 = net.b{2,1}; b2_Num = numel(b2);
TotalNum = IW_Num + LW_Num + b1_Num + b2_Num;
dim=TotalNum;
lb = -1.5;
ub = 1.5;
fobj=@(x) NMSE(x, net, inputs, targets);
N=30; % Number of search agents
T=200; % Maximum number of iterations

[Rabbit_Energy,Rabbit_Location,CNVG]=HHO(N,T,lb,ub,dim,fobj);
net = setwb(net, Rabbit_Location');
getwb(net);
Ytrp=net(Xtr')'; %train
Yvap=net(Xva')'; %validation
Ytsp=net(Xts')'; %test
% de- Normalized train
Ytrtrainpre=deNormal(Ytrp,MaxY,MinY);
Ytrtrainmeas=deNormal(Ytr,MaxY,MinY);
%de- Normalized test
Ytrstestpre=deNormal(Ytsp,MaxY,MinY);
Ytrstestmeas=deNormal(Yts,MaxY,MinY);
%de- Normalized validation
Yvasvalidpre=deNormal(Yvap,MaxY,MinY);
Yvasvalidmes=deNormal(Yva,MaxY,MinY);
save HHOSUB