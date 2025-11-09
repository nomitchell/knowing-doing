import pymunk
import numpy as np
from perlin_noise import PerlinNoise

class PhysicsSimulator:
    """
    A 2D, two-body physics simulator using Pymunk.
    Implements a custom gravitational law and a spatially-coherent "wind" force.
    """
    def __init__(self, dt=1/60.0):
        self.dt = dt

    def _apply_forces(self, space, g, noise, wind_scale):
        p1, p2 = space.bodies

        # Custom gravitational force
        r_vec = p2.position - p1.position
        r_mag_sq = r_vec.get_length_sqrd()
        if r_mag_sq > 1e-6:  # Avoid division by zero
            r_hat = r_vec.normalized()
            force_mag = g * p1.mass * p2.mass / r_mag_sq
            grav_force = force_mag * r_hat
        else:
            grav_force = pymunk.Vec2d.zero()

        # Dynamic distractor (wind force) from Perlin noise
        if wind_scale > 0 and noise is not None:
            pos1 = p1.position / 100.0 # Scale position for smoother noise
            pos2 = p2.position / 100.0
            wind_force1 = pymunk.Vec2d(
                noise([pos1.x, pos1.y]),
                noise([pos1.x + 100, pos1.y + 100]) # Use offsets for a 2D field
            ) * wind_scale
            wind_force2 = pymunk.Vec2d(
                noise([pos2.x, pos2.y]),
                noise([pos2.x + 100, pos2.y + 100])
            ) * wind_scale
        else:
            wind_force1 = pymunk.Vec2d.zero()
            wind_force2 = pymunk.Vec2d.zero()

        p1.force = tuple(grav_force + wind_force1)
        p2.force = tuple(-grav_force + wind_force2)

    def run_trajectory(self, g, wind_scale, steps=200, m1=1.0, m2=1.0):
        """
        Generates a single trajectory.
        For each trajectory, a new persistent Perlin noise field is created.
        """
        space = pymunk.Space()

        # Particle 1
        body1 = pymunk.Body(m1, pymunk.moment_for_circle(m1, 0, 5))
        body1.position = tuple(np.random.uniform(-10, 10, 2))
        body1.velocity = tuple(np.random.uniform(-5, 5, 2))
        space.add(body1)

        # Particle 2
        body2 = pymunk.Body(m2, pymunk.moment_for_circle(m2, 0, 5))
        body2.position = tuple(np.random.uniform(-10, 10, 2))
        body2.velocity = tuple(np.random.uniform(-5, 5, 2))
        space.add(body2)

        # Create a new, persistent noise field for this trajectory
        noise = PerlinNoise(octaves=np.random.uniform(2, 5), seed=np.random.randint(0, 100000))
        
        trajectory = []
        for _ in range(steps):
            self._apply_forces(space, g, noise, wind_scale)
            space.step(self.dt)
            
            state = np.array([
                body1.position.x, body1.position.y,
                body1.velocity.x, body1.velocity.y,
                body2.position.x, body2.position.y,
                body2.velocity.x, body2.velocity.y
            ], dtype=np.float32)
            trajectory.append(state)
        
        return np.array(trajectory)
