import torch,time
D="cuda";torch.cuda.set_per_process_memory_fraction(.08);a=torch.randn(4096,4096,device=D,dtype=torch.bfloat16);torch.cuda.synchronize();x=torch.randn(4,64,32,32,32,device=D,dtype=torch.bfloat16);c=torch.nn.Conv3d(64,64,3,padding=1).to(D,torch.bfloat16)
for r in range(3):
    t=time.time()
    for _ in range(100): b=a@a
    torch.cuda.synchronize();d=time.time()-t;t=time.time()
    with torch.no_grad():
        for _ in range(200): y=c(x)
    torch.cuda.synchronize();e=time.time()-t;z=x.to(memory_format=torch.channels_last_3d);c2=c.to(memory_format=torch.channels_last_3d);t=time.time()
    with torch.no_grad():
        for _ in range(200): y=c2(z)
    torch.cuda.synchronize();g=time.time()-t;c.to(memory_format=torch.contiguous_format);print("matmul TFLOP/s",round(100*2*4096**3/d/1e12,1),"conv3d GMAC/s",round(200*4*32768*64*64*27/e/1e9),"channels-last",round(200*4*32768*64*64*27/g/1e9),flush=True)
