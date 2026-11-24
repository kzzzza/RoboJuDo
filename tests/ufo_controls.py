import numpy as np
from test_ufo_amo import Controls


class RootControls(Controls):
    lag = 0.0
    session = 1

    def get_ctrl_data(self, data):
        result = super().get_ctrl_data(data)
        result.LatentCtrl.update(
            root_position=np.array([0.0, 0.0, 0.0]),
            root_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
            sample_time=self.frame / 30,
            session_id=self.session,
            capture_time=self.clock() - self.lag,
        )
        return result
