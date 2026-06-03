# Robotics Planning and Navigation Suite

This repository contains implementations of several classical and modern robotics planning, control, and navigation algorithms developed as part of advanced coursework in Robotics Planning and Navigation.

The project covers:

- Nonlinear Model Predictive Control (NMPC)
- Trajectory Optimization
- Probabilistic Roadmaps (PRM)
- Minimum Constraint Removal (MCR)
- Hierarchical Navigation Architectures
- Velocity Obstacle (VO) Collision Avoidance
- Model Predictive Path Integral (MPPI) Control
- Manipulator Motion Planning in Configuration Space

---

## Project Overview

### 1. Trajectory Optimization for Narrow Passage Navigation

Developed a gradient-based trajectory optimization framework for a rigid rod navigating through a narrow passage between obstacles.

#### Features

- Continuous collision avoidance
- Smooth trajectory generation
- Holonomic motion planning
- ADAM-based optimization
- Geometric obstacle approximations

---

### 2. Nonlinear Model Predictive Control (NMPC)

Implemented a finite-horizon nonlinear MPC controller for a unicycle robot operating in static and dynamic environments.

#### Features

- Goal tracking
- Soft-constrained collision avoidance
- Dynamic obstacle prediction
- Slack-variable formulation
- Single-circle and multi-circle obstacle approximations
- Real-time control performance

---

### 3. Sequential Navigation using PRM and MCR

Implemented a Probabilistic Roadmap (PRM) planner for multi-stage navigation through environments containing hard and soft constraints.

#### Features

- Configuration-space planning
- Probabilistic Roadmaps (PRM)
- Minimum Constraint Removal (MCR)
- Multi-waypoint navigation
- Persistent obstacle-removal state tracking
- Lexicographic constraint reasoning

---

### 4. Hierarchical Navigation Stack

Built a complete hierarchical navigation architecture integrating:

- Global Planner
- Nonlinear MPC Local Planner
- Navigation Supervisor

#### Features

- Online replanning
- Trap detection
- Partial observability handling
- Dynamic map updates
- Sensor-driven obstacle discovery

---

### 5. Manipulator Motion Planning

Implemented deterministic motion planning for a 2-DOF planar manipulator.

#### Features

- Configuration-space planning
- Continuous collision checking
- Inverse kinematics target resolution
- Deterministic graph search
- Obstacle-aware trajectory generation

---

### 6. Velocity Obstacle Multi-Agent Simulator

Developed a multi-agent simulator with collision avoidance based on Velocity Obstacles (VO).

#### Features

- 35 autonomous agents
- Collision cone reasoning
- Reciprocal avoidance behavior
- Boundary handling
- Real-time collision-free navigation

---

### 7. Model Predictive Path Integral (MPPI) Control

Implemented MPPI control for dynamic goal-reaching in cluttered environments.

#### Features

- Sampling-based optimal control
- Moving goal tracking
- Dynamic obstacle avoidance
- Multi-goal navigation
- Real-time trajectory optimization

---

## Technologies

- Python
- NumPy
- SciPy
- CasADi
- IPOPT
- Matplotlib

---

## Algorithms Implemented

- Nonlinear MPC
- MPPI
- Probabilistic Roadmaps (PRM)
- Minimum Constraint Removal (MCR)
- Velocity Obstacles (VO)
- Collision Cones
- Configuration Space Planning
- Gradient-Based Trajectory Optimization
- Hierarchical Navigation
- Dynamic Obstacle Prediction

---

## Author

M. Akshith

Robotics Research Center

IIIT Hyderabad
