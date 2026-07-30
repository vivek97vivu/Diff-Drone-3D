#!/usr/bin/env python3
"""
Xbox textcontroldronetext

text:
  text X/Y    → text (text/text)
  text Y      → text (text/text)
  text X      → text (text)
  LT / RT       → text / text (text)
  A text        → resetposition
  B text        → textscene
  X text        → text/text
  START          → text

text:
  python testscript/xbox_controller_test.py [--device cuda:0] [--image_size 480 640]
"""

import sys
import os
import argparse
import time

import numpy as np
import torch
import cv2

# comment path comment
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from drone_env import DroneSimulator

# ========== pygame commentinitialcomment ==========
try:
    import pygame
except ImportError:
    print("text pygame：pip install pygame")
    sys.exit(1)


def init_joystick():
    """initialtext，text pygame.joystick.Joystick text None。"""
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("[Warning] text，text fallback (WASD + QE + Space/LShift)")
        return None
    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"[text] text: {js.get_name()}")
    return js


def deadzone(val, threshold=0.15):
    """text。"""
    return val if abs(val) > threshold else 0.0


def parse_args():
    p = argparse.ArgumentParser(description="Xbox textcontroldrone")
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--image_size', type=int, nargs=2, default=[480, 640])
    p.add_argument('--dt', type=float, default=0.02)
    p.add_argument('--thrust_scale', type=float, default=3.0,
                   help='text→text')
    p.add_argument('--mesh_path', type=str, default='data/sample/sample.obj')
    p.add_argument('--focal_length', type=float, default=500.0)
    p.add_argument('--drone_mesh', type=str, default=None,
                   help='dronetext (text)')
    return p.parse_args()


# ========== comment ==========
def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # initialcomment
    joystick = init_joystick()

    # comment (batch_size=1 commentcontrol)
    print("[initialtext] text...")
    env = DroneSimulator(
        batch_size=1,
        dt=args.dt,
        device=device,
        mesh_path=args.mesh_path,
        image_size=tuple(args.image_size),
        focal_length=args.focal_length,
        enable_random_scene=True,
        drone_mesh_path=args.drone_mesh,
        noise_std=0.0,     # commentcontrolcomment
        grad_decay=1.0,    # comment
    )
    env.safe_reset()
    print(f"[initialtext] text | position: {env.p[0].cpu().tolist()}")

    # comment
    rgb, depth = env.render(return_tensor=False)
    print(f"[text] RGB shape: {rgb.shape}, Depth shape: {depth.shape}")

    # comment
    win_name = "Drone Manual Control (Xbox / Keyboard)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, args.image_size[1], args.image_size[0])

    # controlcomment
    third_person = False
    running = True
    frame_count = 0
    fps_timer = time.time()
    fps_display = 0.0

    # comment fallback comment
    key_state = {'w': False, 's': False, 'a': False, 'd': False,
                 'q': False, 'e': False, 'space': False, 'lshift': False}

    print("\n=== controltext ===")
    if joystick:
        print("text: text/text  |  textY: text/text")
        print("LT: text  RT: text  |  A: reset  B: textscene  X: text  START: text")
    print("text: WASD=text  Space/LShift=text  Q/E=text  R=reset  N=textscene  ESC=text")
    print("================\n")

    while running:
        # ---- 1. comment ----
        ax_forward = 0.0   # comment (comment=comment)
        ax_lateral = 0.0   # comment (comment=comment)
        ax_vertical = 0.0  # comment (comment=comment)
        thrust_gain = 1.0
        reset_flag = False
        scene_flag = False

        # pygame comment
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.JOYBUTTONDOWN:
                if event.button == 0:  # A
                    reset_flag = True
                elif event.button == 1:  # B
                    scene_flag = True
                elif event.button == 2:  # X
                    third_person = not third_person
                    print(f"[text] {'text' if third_person else 'text'}")
                elif event.button == 7:  # START
                    running = False

        # OpenCV comment (1ms comment)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            running = False
        elif key == ord('r'):
            reset_flag = True
        elif key == ord('n'):
            scene_flag = True
        elif key == ord('x'):
            third_person = not third_person
            print(f"[text] {'text' if third_person else 'text'}")

        # comment
        if joystick:
            ax_lateral = deadzone(joystick.get_axis(0))    # comment X
            ax_forward = -deadzone(joystick.get_axis(1))   # comment Y (comment)
            ax_vertical = -deadzone(joystick.get_axis(3))  # comment Y
            # LT / RT (axis 4 & 5 comment Linux Xbox comment -1~1)
            lt = (joystick.get_axis(4) + 1.0) / 2.0 if joystick.get_numaxes() > 4 else 0.0
            rt = (joystick.get_axis(5) + 1.0) / 2.0 if joystick.get_numaxes() > 5 else 0.0
            thrust_gain = 1.0 - 0.5 * lt + 0.5 * rt  # LT comment，RT comment
        else:
            # comment fallback: comment
            # comment: cv2.waitKey comment，comment pygame comment
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]: ax_forward = 1.0
            if keys[pygame.K_s]: ax_forward = -1.0
            if keys[pygame.K_a]: ax_lateral = -1.0
            if keys[pygame.K_d]: ax_lateral = 1.0
            if keys[pygame.K_SPACE]: ax_vertical = 1.0
            if keys[pygame.K_LSHIFT]: ax_vertical = -1.0

        # ---- 2. commentreset ----
        if reset_flag:
            env.safe_reset()
            print(f"[reset] position: {env.p[0].cpu().tolist()}")
            continue
        if scene_flag:
            env.randomize_scene()
            env.safe_reset()
            print("[scene] textreset")
            continue

        # ---- 3. commentvelocitycomment ----
        # ENU coordinate system: X=comment, Y=comment, Z=comment
        # commentdronecomment (R comment) comment/comment
        R_body = env.R[0]  # (3, 3), comment = comment
        body_x = R_body[:, 0]  # comment (comment)
        body_y = R_body[:, 1]  # comment (comment)

        # comment/comment
        forward_proj = body_x.clone()
        forward_proj[2] = 0.0
        norm = forward_proj.norm()
        if norm > 1e-6:
            forward_proj = forward_proj / norm

        left_proj = body_y.clone()
        left_proj[2] = 0.0
        norm = left_proj.norm()
        if norm > 1e-6:
            left_proj = left_proj / norm

        scale = args.thrust_scale * thrust_gain
        # comment = comment (g) + comment
        g = env.g_std[0]  # (3,), comment
        act_delta = (ax_forward * forward_proj + ax_lateral * (-left_proj) + 
                     ax_vertical * torch.tensor([0.0, 0.0, 1.0], device=device))
        act_cmd = g + act_delta * scale  # (3,)
        act_cmd = act_cmd.unsqueeze(0)   # (1, 3)

        # ---- 4. comment ----
        env.step(act_cmd)

        # ---- 5. comment ----
        rgb, depth = env.render(return_tensor=False)

        # comment batch
        if rgb.ndim == 4:
            rgb_frame = rgb[0]
        else:
            rgb_frame = rgb

        # BGR for OpenCV
        bgr = cv2.cvtColor((rgb_frame * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # ---- 6. HUD comment ----
        pos = env.p[0].detach().cpu().numpy()
        vel = env.v[0].detach().cpu().numpy()
        spd = np.linalg.norm(vel)
        alt = pos[2]

        # FPS comment
        frame_count += 1
        elapsed = time.time() - fps_timer
        if elapsed > 0.5:
            fps_display = frame_count / elapsed
            frame_count = 0
            fps_timer = time.time()

        hud_lines = [
            f"FPS: {fps_display:.0f}",
            f"Pos: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})",
            f"Alt: {alt:.2f}m  Spd: {spd:.2f}m/s",
            f"Gain: {thrust_gain:.1f}x",
            f"View: {'3rd' if third_person else '1st'}",
        ]
        y0 = 25
        for i, line in enumerate(hud_lines):
            cv2.putText(bgr, line, (10, y0 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

        cv2.imshow(win_name, bgr)

    # comment
    cv2.destroyAllWindows()
    pygame.quit()
    print("[text] textcontroltext")


if __name__ == '__main__':
    main()
