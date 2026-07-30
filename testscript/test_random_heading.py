"""
textinitialtext

validation：
1. reset() textdronetext R text
2. R text (text + det=1)
3. pitch text roll text (R[2,2] == 1)
4. text reset text
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

def test_random_heading():
    from drone_env import DroneSimulator
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    B = 16
    
    sim = DroneSimulator(
        batch_size=B,
        device=device,
        mesh_path='./data/sample/sample4.obj',
        image_size=(48, 64),
        focal_length=32.0,
        num_samples=1000,
        subdivide_times=0,
    )
    
    # Test 1: R comment batch comment
    sim.reset()
    R = sim.R.clone()
    yaws = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    assert not torch.allclose(yaws, yaws[0].expand_as(yaws), atol=1e-3), \
        "textdronetext，text"
    print(f"[PASS] Batchtext: {yaws.cpu().numpy()}")
    
    # Test 2: R comment
    identity = torch.eye(3, device=device).unsqueeze(0).expand(B, -1, -1)
    RRt = torch.bmm(R, R.transpose(1, 2))
    assert torch.allclose(RRt, identity, atol=1e-5), "R text"
    dets = torch.det(R)
    assert torch.allclose(dets, torch.ones(B, device=device), atol=1e-5), "det(R) != 1"
    print("[PASS] R text")
    
    # Test 3: pitch=roll=0 (R[2,2]=1, R[2,0]=R[2,1]=0)
    assert torch.allclose(R[:, 2, 2], torch.ones(B, device=device), atol=1e-5), "R[2,2] != 1"
    assert torch.allclose(R[:, 2, 0], torch.zeros(B, device=device), atol=1e-5), "R[2,0] != 0"
    assert torch.allclose(R[:, 2, 1], torch.zeros(B, device=device), atol=1e-5), "R[2,1] != 0"
    print("[PASS] pitch=roll=0, text yaw text")
    
    # Test 4: comment reset commentresult
    yaws_1 = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    sim.reset()
    yaws_2 = torch.atan2(sim.R[:, 1, 0], sim.R[:, 0, 0])
    assert not torch.allclose(yaws_1, yaws_2, atol=1e-3), \
        "text reset text"
    print("[PASS] text reset text")
    
    print("\n=== text ===")

if __name__ == '__main__':
    test_random_heading()
