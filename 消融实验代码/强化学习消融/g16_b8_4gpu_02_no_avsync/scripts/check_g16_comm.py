import torch, torch.distributed as dist
dist.init_process_group("gloo")
rank=dist.get_rank()
dev=torch.device("cuda",rank)
x=torch.full((4*1024*1024,),float(rank+1),device=dev).cpu()
dist.all_reduce(x)
assert x.min().item()==x.max().item()==3.
print(rank,"Gloo CPU gradient sum OK",torch.cuda.get_device_name(dev))
dist.destroy_process_group()
