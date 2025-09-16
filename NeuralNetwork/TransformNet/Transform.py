import torch 
import torch.nn as nn
import torch.nn.functional as F
import math
#Transform模型
class Transformer(nn.Module):
    def __init__(self,src_vocab_size,tgt_vocab_size,d_model=512,n_head=8,
                 num_encoder_layers=6,num_decoder_layers=6,d_ff=2048,max_seq_length=5000,dropout=0.1):
        super(Transformer,self).__init__()
        self.d_model = d_model
        self.encoder_embedding=nn.Embedding(src_vocab_size,d_model)
        self.decoder_embedding=nn.Embedding(tgt_vocab_size,d_model)
        self.positional_encoding=PositionalEncoding(d_model,max_seq_length)

        
        self.ecoder_layers=nn.ModuleList([
            EncoderLayer(d_model,n_head,d_ff,dropout) for _ in range(num_encoder_layers)
        ])
        
        self.decoder_layers=nn.ModuleList([
            DecoderLayer(d_model,n_head,d_ff,dropout) for _ in range(num_decoder_layers)

        ])

        self.fc_out=nn.Linear(d_model,tgt_vocab_size)
        self.dropout=nn.Dropout(dropout)
    def forward(self,src,tgt,src_mask=None,tgt_mask=None):
        #编码器
        enc_output=self.encoder_embedding(src)
        enc_output=self.positional_encoding(enc_output)
        enc_output=self.dropout(enc_output)

        for layer in self.ecoder_layers:
            enc_output=layer(enc_output,src_mask)
        
        #解码器
        dec_output=self.decoder_embedding(tgt)
        dec_output=self.positional_encoding(dec_output)
        dec_output=self.dropout(dec_output)

        for layer in self.decoder_layers:
            dec_output=layer(dec_output,enc_output,src_mask,tgt_mask)

        output=self.fc_out(dec_output)
        return output            

#位置编码
class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=5000):
        super(PositionalEncoding,self).__init__()

        pe=torch.zeros(max_len,d_model)
        position=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))

        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        pe=pe.unsqueeze(0).transpose(0,1)
        self.register_buffer('pe',pe)

    def forward(self,x):
        return x+self.pe[:x.size(0),:]    

#多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,n_head,dropout=0.1):
        super(MultiHeadAttention,self).__init__()
        self.n_head=n_head
        self.d_model=d_model
        self.d_k=d_model//n_head
        self.d_v=d_model//n_head

        #Attention 中的Q,K,V权重(W)矩阵
        self.w_q=nn.Linear(d_model,d_model)
        self.w_k=nn.Linear(d_model,d_model)
        self.w_v=nn.Linear(d_model,d_model)
        self.w_o=nn.Linear(d_model,d_model)

        self.dropout=nn.Dropout(dropout)
        self.layer_norm=nn.LayerNorm(d_model)

    def forward(self,q,k,v,mask=None):
        batch_size=q.size(0)
        
        #线性变换并分头
        q=self.w_q(q).view(batch_size,-1,self.n_head,self.d_k).transpose(1,2)
        k=self.w_k(k).view(batch_size,-1,self.n_head,self.d_k).transpose(1,2)
        v=self.w_v(v).view(batch_size,-1,self.n_head,self.d_v).transpose(1,2)

        #计算注意力
        scores=torch.matmul(q,k.transpose(-2,-1))/math.sqrt(self.d_k)
        if mask is None:
            scores=scores.masked_fill(mask==0,-1e9)

        attn=F.softmax(scores,dim=-1)
        attn=self.dropout(attn)

        #应用注意力权重并合头
        output=torch.matmul(attn,v)
        output=output.transpose(1,2).contiguous().view(batch_size,-1,self.d_model)
        output=self.w_o(output)
        
        
        return output    

#前馈神经网络
class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff=2048,dropout=0.1):
        super(FeedForward,self).__init__()

        self.liear1=nn.Linear(d_model,d_ff)
        self.dropout=nn.Dropout(dropout)
        self.liear2=nn.Linear(d_ff,d_model)
        self.layer_norm=nn.LayerNorm(d_model)

    def forward(self,x):
        residual=x
        x=F.relu(self.liear1(x))
        x=self.dropout(x)
        x=self.liear2(x)
        return self.layer_norm(x+residual)
#编码层
class EncoderLayer(nn.Module):
    def __init__(self,d_model,n_head,d_ff,dropout=0.1):
        super(EncoderLayer,self).__init__()
        self.self_attn=MultiHeadAttention(d_model,n_head,dropout)
        self.feed_forward=FeedForward(d_model,d_ff,dropout)

    def forward(self,x,mask=None):
        x=self.self_attn(x,x,x,mask)
        x=self.feed_forward(x)
        return x        

#解码层
class DecoderLayer(nn.Module):
    def __init__(self,d_model,n_head,d_ff,dropout=0.1):
        super(DecoderLayer,self).__init__()
        self.self_attn=MultiHeadAttention(d_model,n_head,dropout)
        self.enc_attn=MultiHeadAttention(d_model,n_head,dropout)
        self.feed_forward=FeedForward(d_model,d_ff,dropout)

    def forward(self,x,enc_output,src_mask=None,tgt_mask=None):
        x=self.self_attn(x,x,x,tgt_mask)
        x=self.enc_attn(x,enc_output,enc_output,src_mask)
        x=self.feed_forward(x)
        return x