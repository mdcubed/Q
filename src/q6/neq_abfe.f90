!------------------------------------------------------------------------------!
! Pure piecewise-linear multi-channel lambda(t) schedule for NEQ-TI ABFE in Q6.!
!------------------------------------------------------------------------------!
module neq_abfe
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private

  type, public :: neq_channel_type
    real(8) :: start_val = 1.0_8
    real(8) :: end_val   = 0.0_8
    real(8) :: t0        = 0.0_8
    real(8) :: t1        = 1.0_8
  end type neq_channel_type

  type, public :: neq_abfe_config_type
    logical :: active         = .false.
    logical :: reverse        = .false.
    logical :: coupled_lambda = .false.
    integer :: work_interval  = 100
    character(len=200) :: work_file = 'neq.work'
    type(neq_channel_type) :: restr = neq_channel_type(1.0_8, 1.0_8, 0.0_8, 1.0_8)
    type(neq_channel_type) :: elec  = neq_channel_type(1.0_8, 0.0_8, 0.0_8, 0.4_8)
    type(neq_channel_type) :: vdw   = neq_channel_type(1.0_8, 0.0_8, 0.4_8, 1.0_8)
  end type neq_abfe_config_type

  public :: neq_default_config
  public :: eval_piecewise_linear
  public :: eval_neq_progress
  public :: eval_neq_schedule
  public :: validate_neq_config

contains

  pure function neq_default_config() result(cfg)
    type(neq_abfe_config_type) :: cfg
    cfg%active         = .false.
    cfg%reverse        = .false.
    cfg%coupled_lambda = .false.
    cfg%work_interval  = 100
    cfg%work_file      = 'neq.work'
    cfg%restr = neq_channel_type(1.0_8, 1.0_8, 0.0_8, 1.0_8)
    cfg%elec  = neq_channel_type(1.0_8, 0.0_8, 0.0_8, 0.4_8)
    cfg%vdw   = neq_channel_type(1.0_8, 0.0_8, 0.4_8, 1.0_8)
  end function neq_default_config

  pure real(8) function clamp01(val) result(res)
    real(8), intent(in) :: val
    if (val < 0.0_8) then
      res = 0.0_8
    else if (val > 1.0_8) then
      res = 1.0_8
    else
      res = val
    end if
  end function clamp01

  pure real(8) function eval_piecewise_linear(u_eff, ch) result(lam)
    ! Linearly ramp from ch%start_val to ch%end_val over u_eff in [t0, t1],
    ! clamped to start_val for u_eff <= t0 and end_val for u_eff >= t1.
    real(8), intent(in)                :: u_eff
    type(neq_channel_type), intent(in) :: ch
    real(8) :: frac, lo, hi

    if (u_eff <= ch%t0) then
      lam = ch%start_val
    else if (u_eff >= ch%t1) then
      lam = ch%end_val
    else
      frac = (u_eff - ch%t0) / (ch%t1 - ch%t0)
      lam = ch%start_val + frac * (ch%end_val - ch%start_val)
      lo = min(ch%start_val, ch%end_val)
      hi = max(ch%start_val, ch%end_val)
      if (lam < lo) lam = lo
      if (lam > hi) lam = hi
    end if
  end function eval_piecewise_linear

  pure real(8) function eval_neq_progress(step, nsteps, reverse) result(u_eff)
    ! Normalized progress u in [0, 1]; reverse traverses 1 - u identically
    ! to forward at (nsteps - step) so forward/reverse protocols match bit-for-bit.
    integer, intent(in) :: step, nsteps
    logical, intent(in) :: reverse
    real(8) :: u

    if (nsteps <= 0) then
      u = 0.0_8
      if (reverse) then
        u_eff = 1.0_8
      else
        u_eff = 0.0_8
      end if
      return
    end if

    if (reverse) then
      if (step <= 0) then
        u_eff = 1.0_8
      else if (step >= nsteps) then
        u_eff = 0.0_8
      else
        u_eff = clamp01(real(nsteps - step, 8) / real(nsteps, 8))
      end if
    else
      if (step <= 0) then
        u_eff = 0.0_8
      else if (step >= nsteps) then
        u_eff = 1.0_8
      else
        u_eff = clamp01(real(step, 8) / real(nsteps, 8))
      end if
    end if
  end function eval_neq_progress

  pure subroutine eval_neq_schedule(step, nsteps, cfg, lam_restr, lam_elec, lam_vdw)
    integer, intent(in)                    :: step, nsteps
    type(neq_abfe_config_type), intent(in) :: cfg
    real(8), intent(out)                   :: lam_restr, lam_elec, lam_vdw
    real(8) :: u_eff

    u_eff     = eval_neq_progress(step, nsteps, cfg%reverse)
    lam_restr = eval_piecewise_linear(u_eff, cfg%restr)
    lam_vdw   = eval_piecewise_linear(u_eff, cfg%vdw)
    if (cfg%coupled_lambda) then
      lam_elec = lam_vdw
    else
      lam_elec = eval_piecewise_linear(u_eff, cfg%elec)
    end if
  end subroutine eval_neq_schedule

  pure logical function valid_channel(ch) result(ok)
    type(neq_channel_type), intent(in) :: ch
    ok = ieee_is_finite(ch%start_val) .and. ieee_is_finite(ch%end_val) .and. &
         ieee_is_finite(ch%t0) .and. ieee_is_finite(ch%t1) .and. &
         ch%start_val >= 0.0_8 .and. ch%start_val <= 1.0_8 .and. &
         ch%end_val   >= 0.0_8 .and. ch%end_val   <= 1.0_8 .and. &
         ch%t0        >= 0.0_8 .and. ch%t0        <= 1.0_8 .and. &
         ch%t1        >= 0.0_8 .and. ch%t1        <= 1.0_8 .and. &
         ch%t0        <= ch%t1
  end function valid_channel

  pure subroutine validate_neq_config(cfg, ok, errmsg)
    type(neq_abfe_config_type), intent(in) :: cfg
    logical, intent(out)                   :: ok
    character(len=*), intent(out)          :: errmsg

    ok = .true.
    errmsg = ''
    if (cfg%work_interval < 1) then
      ok = .false.
      errmsg = 'work_interval must be >= 1'
      return
    end if
    if (len_trim(cfg%work_file) == 0) then
      ok = .false.
      errmsg = 'work_file must be non-empty'
      return
    end if
    if (.not. valid_channel(cfg%restr)) then
      ok = .false.
      errmsg = 'invalid restr_schedule (require 0<=start,end<=1 and 0<=t0<=t1<=1)'
      return
    end if
    if (.not. valid_channel(cfg%elec)) then
      ok = .false.
      errmsg = 'invalid elec_schedule (require 0<=start,end<=1 and 0<=t0<=t1<=1)'
      return
    end if
    if (.not. valid_channel(cfg%vdw)) then
      ok = .false.
      errmsg = 'invalid vdw_schedule (require 0<=start,end<=1 and 0<=t0<=t1<=1)'
      return
    end if
  end subroutine validate_neq_config

end module neq_abfe
