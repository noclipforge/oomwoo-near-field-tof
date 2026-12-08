#!/usr/bin/env python3
# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Generate the SDF test worlds + ground-truth JSON.  Run from repo root:
    python tools/gen_worlds.py
Writes oomwoo_near_field/worlds/{clear_floor,obstacle_arena}.sdf and
oomwoo_near_field/worlds/obstacle_arena.json (ground truth poses/sizes)."""
import json
import math
import os

OUT = os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'worlds')

HEADER = """<?xml version="1.0"?>
<sdf version="1.10">
  <world name="default">
    <scene>
      <shadows>false</shadows>
      <ambient>0.4 0.4 0.4 1</ambient>
      <background>0.7 0.7 0.7 1</background>
    </scene>
    <physics type="ode">
      <real_time_update_rate>1000</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
    </physics>
    <plugin name="gz::sim::systems::Physics" filename="gz-sim-physics-system"/>
    <plugin name="gz::sim::systems::UserCommands" filename="gz-sim-user-commands-system"/>
    <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system"/>
    <plugin name="gz::sim::systems::Sensors" filename="gz-sim-sensors-system">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin name="gz::sim::systems::Imu" filename="gz-sim-imu-system"/>
    <plugin name="gz::sim::systems::Contact" filename="gz-sim-contact-system"/>
    <gravity>0 0 -9.8</gravity>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.3 0.2 -1</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>
          <material><ambient>0.6 0.55 0.45 1</ambient><diffuse>0.6 0.55 0.45 1</diffuse></material>
        </visual>
      </link>
    </model>
"""
FOOTER = "  </world>\n</sdf>\n"


def box(name, x, y, z, yaw, sx, sy, sz, color='0.8 0.2 0.2 1'):
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
    </model>
"""


def cable(name, x, y, radius, length, color='0.1 0.1 0.1 1', yaw=0.0):
    # cylinder axis (local z) rotated onto world y: roll 90 deg
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {radius} {math.pi/2} 0 {yaw}</pose>
      <link name="link">
        <collision name="c"><geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
    </model>
"""


def walls(x0, x1, y0, y1, h=0.6, t=0.1):
    cx, cy, w, l = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    s = ''
    s += box('wall_n', cx, y1 + t / 2, h / 2, 0, w + 2 * t, t, h, '0.9 0.9 0.9 1')
    s += box('wall_s', cx, y0 - t / 2, h / 2, 0, w + 2 * t, t, h, '0.9 0.9 0.9 1')
    s += box('wall_e', x1 + t / 2, cy, h / 2, 0, t, l, h, '0.9 0.9 0.9 1')
    s += box('wall_w', x0 - t / 2, cy, h / 2, 0, t, l, h, '0.9 0.9 0.9 1')
    return s


# type: (sx along approach x, sy lateral, height, kind)
TYPES = {
    'cable': dict(kind='cylinder', radius=0.005, length=0.6, sx=0.01, sy=0.6, h=0.01),
    'sock': dict(kind='box', sx=0.08, sy=0.20, h=0.03),
    'shoe': dict(kind='box', sx=0.10, sy=0.28, h=0.06),
    'bar': dict(kind='box', sx=0.03, sy=0.50, h=0.02),
    'rug': dict(kind='box', sx=0.60, sy=0.80, h=0.003),   # false-positive trap
    'post': dict(kind='box', sx=0.20, sy=0.20, h=0.40),   # tall control: LiDAR MUST see it
}
ARENA = dict(x0=-4.5, x1=4.5, y0=-9.5, y1=12.5)
# tuned set: thresholds were developed against these cells (poses frozen since baseline-v1)
CELL_Y = {'cable': -7.0, 'sock': -3.5, 'shoe': 0.0, 'bar': 3.5, 'rug': 7.0, 'post': 0.0}
CELL_X = {'post': -3.6}
# held-out set: other positions, yaws and slightly different sizes; never used for tuning
HELD = {
    'cable_h': dict(kind='cylinder', radius=0.006, length=0.5, sx=0.012, sy=0.5, h=0.012,
                    x=2.8, y=-8.0, yaw=math.radians(20)),
    'sock_h': dict(kind='box', sx=0.07, sy=0.18, h=0.035, x=2.8, y=-5.0, yaw=math.radians(-35)),
    'shoe_h': dict(kind='box', sx=0.09, sy=0.25, h=0.05, x=2.8, y=-2.0, yaw=math.radians(15)),
    'bar_h': dict(kind='box', sx=0.025, sy=0.40, h=0.02, x=2.8, y=1.0, yaw=math.radians(-25)),
    'rug_h': dict(kind='box', sx=0.50, sy=0.70, h=0.003, x=2.8, y=4.0, yaw=math.radians(30), trap=True),
}
# 2 cm threshold-crossing trap: a 0.3 m ramp rising 20 mm then a 20 mm plateau (robot must drive over)
STEP = dict(x=0.4, y=10.5, sx=0.8, sy=0.8, h=0.02)


def step_models(x0, y, h=0.02, ramp=0.30, plateau=0.50, width=0.8):
    ang = math.atan2(h, ramp)
    L = math.hypot(ramp, h)
    s = f"""    <model name="step_ramp">
      <static>true</static>
      <pose>{x0 + ramp/2} {y} 0 0 {-ang} 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{L} {width} {h}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{L} {width} {h}</size></box></geometry>
          <material><ambient>0.5 0.4 0.2 1</ambient><diffuse>0.5 0.4 0.2 1</diffuse></material></visual>
      </link>
    </model>
"""
    return s + box('step_plateau', x0 + ramp + plateau / 2, y, h / 2, 0, plateau, width, h, '0.5 0.4 0.2 1')


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'clear_floor.sdf'), 'w') as f:
        f.write(HEADER + walls(-8, 8, -5, 5) + FOOTER)
    gt = {'arena': ARENA, 'objects': {}}
    s = HEADER + walls(**{k: v for k, v in ARENA.items()})

    def add(name, t, x, y, yaw, group, **extra):
        nonlocal s
        if t['kind'] == 'cylinder':
            s += cable(name, x, y, t['radius'], t['length'], yaw=yaw)
        else:
            s += box(name, x, y, t['h'] / 2, yaw, t['sx'], t['sy'], t['h'],
                     '0.3 0.3 0.8 1' if extra.get('trap') else '0.8 0.2 0.2 1')
        gt['objects'][name] = dict(x=x, y=y, yaw=yaw, sx=t['sx'], sy=t['sy'], h=t['h'],
                                   kind=t['kind'], group=group, **extra)

    for name, t in TYPES.items():
        add(name, t, CELL_X.get(name, 0.0), CELL_Y[name], 0.0, 'tuned',
            trap=(name == 'rug'), control=(name == 'post'))
    for name, t in HELD.items():
        add(name, t, t['x'], t['y'], t['yaw'], 'heldout', trap=t.get('trap', False))
    s += step_models(STEP['x'] - STEP['sx'] / 2, STEP['y'])
    gt['objects']['step'] = dict(x=STEP['x'], y=STEP['y'], yaw=0.0, sx=STEP['sx'], sy=STEP['sy'],
                                 h=STEP['h'], kind='ramp', group='tuned', climb=True)
    with open(os.path.join(OUT, 'obstacle_arena.sdf'), 'w') as f:
        f.write(s + FOOTER)
    with open(os.path.join(OUT, 'obstacle_arena.json'), 'w') as f:
        json.dump(gt, f, indent=1)
    print('wrote worlds to', os.path.abspath(OUT))


if __name__ == '__main__':
    main()
