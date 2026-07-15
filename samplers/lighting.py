import blenderproc as bproc
import numpy as np

class Lighting(object):
    def __init__(self, lighting_configs):
        self.lighting_configs = lighting_configs

        # 设置光源
        self.light = bproc.types.Light()

        # 设置冷暖色调
        self.warm = np.array(lighting_configs["warm"])
        self.cold = np.array(lighting_configs["cold"])

    def get_random_energy(self):
        return np.random.uniform(self.lighting_configs["energy"]["min"], self.lighting_configs["energy"]["max"])
    

    def set_energy_and_cold(self):
        t = np.random.rand()
        color = self.warm * t + self.cold * (1-t)
        color += np.random.normal(0, 0.02, 3)
        color = np.clip(color, 0.7, 1.0)
        
        energy = self.get_random_energy()

        self.light.set_energy(energy)
        self.light.set_color(color)

    def set_location(self, base_location):
        lighting_location = bproc.sampler.shell(
            center=base_location,
            radius_min=self.lighting_configs["location"]["radius_min"],
            radius_max=self.lighting_configs["location"]["radius_max"],
            elevation_min=self.lighting_configs["location"]["elevation_min"],
            elevation_max=self.lighting_configs["location"]["elevation_max"]
        )

        self.light.set_location(lighting_location)