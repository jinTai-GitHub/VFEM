import numpy as np
import empymod


def get_time(time, r_time):
    """Additional time for ramp.

    Because of the arbitrary waveform, we need to compute some times before and
    after the actually wanted times for interpolation of the waveform.

    Some implementation details: The actual times here don't really matter. We
    create a vector of time.size+2, so it is similar to the input times and
    accounts that it will require a bit earlier and a bit later times. Really
    important are only the minimum and maximum times. The Fourier DLF, with
    `pts_per_dec=-1`, computes times from minimum to at least the maximum,
    where the actual spacing is defined by the filter spacing. It subsequently
    interpolates to the wanted times. Afterwards, we interpolate those again to
    compute the actual waveform response.

    Note: We could first call `waveform`, and get the actually required times
          from there. This would make this function obsolete. It would also
          avoid the double interpolation, first in `empymod.model.time` for the
          Fourier DLF with `pts_per_dec=-1`, and second in `waveform`. Doable.
          Probably not or marginally faster. And the code would become much
          less readable.

    Parameters
    ----------
    time : ndarray
        Desired times

    r_time : ndarray
        Waveform times

    Returns
    -------
    time_req : ndarray
        Required times
    """
    tmin = np.log10(max(time.min()-r_time.max(), 1e-10)) # 波形结束到第一个时间道之间的时间
    tmax = np.log10(time.max()-r_time.min()) # 波形开始到最后一个时间道之间的时间
    print(f"tmin={np.power(10,tmin)}, tmax={np.power(10,tmax)}")
    return np.logspace(tmin, tmax, time.size+2)



def get_waveform_times(waveform_type):
    pass
if __name__ == "__main__":
    wave_form_times_big = np.r_[-2.35e-3, -2.35e-3+1.21e-3, -2.35e-3+1.32e-3, 0.0] # senonds s TrapezoidWaveform
    wave_form_times_small = np.r_[(14.29-14.69)*1e-3, (14.52-14.69)*1e-3, 0.0] # senonds s TriangularWaveform

    wave_form_currents_big = np.r_[0.0, 1.0, 1.0, 0.0] # Ampere
    wave_form_currents_small = np.r_[0.0, 1.0, 0.0] # Ampere

    wave_form_injected_current_big = 440 # Ampere
    wave_form_injected_current_small = 110 # Ampere 还不自知道，需要问许权

    
    usedCoulmn=slice(0,22)
    time_system = np.array([0.000205729166666667,0.000210937500000000,0.000216145833333333,0.000221354166666667,0.000226562500000000,0.000234375000000000,0.000244791666666667,0.000260416666666667,0.000283854166666667,0.000312500000000000,0.000354166666666667,0.000411458333333333,0.000489583333333333,0.000598958333333333,0.000747395833333333,0.000953125000000000,0.00123697916666667,0.00162500000000000,0.00215885416666667,0.00289583333333333,0.00391145833333333,0.00530989583333333,0.00723437500000000,0.00988541666666667])
    off_time_big = time_system[usedCoulmn]

    eval_time_big = get_time(off_time_big, wave_form_times_big)
    print(f"off_time_big{off_time_big.size}={off_time_big}")
    print(f"eval_time_big_{eval_time_big.size}={eval_time_big}")

    print(f"empymod.filters.Hankel().available:{empymod.filters.Hankel().available}")
    print(f"empymod.filters.Fourier().available:{empymod.filters.Fourier().available}")

    time_eval_checked, freq_required, ft, ftarg = empymod.utils.check_time(
        time=eval_time_big,          # Required times
        signal=-1,           # Switch-off response
        ft='dlf',           # Use DLF
        ftarg={'dlf': 'key_101_2012'},
        verb=3,)
    print(f"time_eval_checked:{time_eval_checked.size}={time_eval_checked}")
    print(f"freq_required:{freq_required.size}={freq_required[:5]}...\n{freq_required[-5:]}")
    print(f"ft:{ft},ftarg:{ftarg}")


    #simulation
    # rhos = 

