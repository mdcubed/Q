!------------------------------------------------------------------------------!
! Unit tests for neq_abfe piecewise-linear multi-channel schedule module.      !
!------------------------------------------------------------------------------!
program test_neq_abfe
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use neq_abfe
  implicit none

  integer :: failures
  failures = 0

  call test_default_forward_schedule(failures)
  call test_exact_reverse_symmetry(failures)
  call test_clamping_and_out_of_range(failures)
  call test_coupled_lambda_mode(failures)
  call test_config_validation(failures)

  if (failures /= 0) then
    write(*,'(a,i0)') 'neq_abfe tests failed: ', failures
    error stop 1
  end if
  write(*,'(a)') 'neq_abfe unit tests passed'

contains

  subroutine check_close(label, got, expected, tol, nfail)
    character(*), intent(in) :: label
    real(8), intent(in)      :: got, expected, tol
    integer, intent(inout)   :: nfail
    if (.not. ieee_is_finite(got) .or. abs(got - expected) > tol) then
      write(*,'(a,2(1x,es20.12))') 'FAIL '//trim(label)//': got/expected = ', got, expected
      nfail = nfail + 1
    end if
  end subroutine check_close

  subroutine test_default_forward_schedule(nfail)
    integer, intent(inout) :: nfail
    type(neq_abfe_config_type) :: cfg
    real(8) :: lr, le, lv

    cfg = neq_default_config()
    cfg%active = .true.

    ! u = 0.0: fully coupled
    call eval_neq_schedule(0, 100, cfg, lr, le, lv)
    call check_close('fwd u=0.0 restr', lr, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.0 elec',  le, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.0 vdw',   lv, 1.0_8, 1.0e-14_8, nfail)

    ! u = 0.2: halfway through elec ramp [0.0, 0.4], vdw untouched at 1.0
    call eval_neq_schedule(20, 100, cfg, lr, le, lv)
    call check_close('fwd u=0.2 restr', lr, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.2 elec',  le, 0.5_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.2 vdw',   lv, 1.0_8, 1.0e-14_8, nfail)

    ! u = 0.4: elec finished (0.0), vdw starts (1.0)
    call eval_neq_schedule(40, 100, cfg, lr, le, lv)
    call check_close('fwd u=0.4 restr', lr, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.4 elec',  le, 0.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.4 vdw',   lv, 1.0_8, 1.0e-14_8, nfail)

    ! u = 0.7: halfway through vdw ramp [0.4, 1.0], elec clamped at 0.0
    call eval_neq_schedule(70, 100, cfg, lr, le, lv)
    call check_close('fwd u=0.7 restr', lr, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.7 elec',  le, 0.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=0.7 vdw',   lv, 0.5_8, 1.0e-14_8, nfail)

    ! u = 1.0: fully decoupled
    call eval_neq_schedule(100, 100, cfg, lr, le, lv)
    call check_close('fwd u=1.0 restr', lr, 1.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=1.0 elec',  le, 0.0_8, 1.0e-14_8, nfail)
    call check_close('fwd u=1.0 vdw',   lv, 0.0_8, 1.0e-14_8, nfail)
  end subroutine test_default_forward_schedule

  subroutine test_exact_reverse_symmetry(nfail)
    integer, intent(inout) :: nfail
    type(neq_abfe_config_type) :: cfg_fwd, cfg_rev
    integer :: step, nsteps
    real(8) :: lr_f, le_f, lv_f, lr_r, le_r, lv_r

    cfg_fwd = neq_default_config()
    cfg_fwd%active = .true.
    cfg_fwd%restr = neq_channel_type(0.2_8, 0.9_8, 0.1_8, 0.8_8)
    cfg_fwd%elec  = neq_channel_type(1.0_8, 0.0_8, 0.0_8, 0.35_8)
    cfg_fwd%vdw   = neq_channel_type(1.0_8, 0.0_8, 0.35_8, 0.95_8)

    cfg_rev = cfg_fwd
    cfg_rev%reverse = .true.

    nsteps = 37
    do step = 0, nsteps
      call eval_neq_schedule(step, nsteps, cfg_fwd, lr_f, le_f, lv_f)
      call eval_neq_schedule(nsteps - step, nsteps, cfg_rev, lr_r, le_r, lv_r)
      if (lr_f /= lr_r .or. le_f /= le_r .or. lv_f /= lv_r) then
        write(*,'(a,i0)') 'FAIL reverse symmetry mismatch at step ', step
        nfail = nfail + 1
      end if
    end do
  end subroutine test_exact_reverse_symmetry

  subroutine test_clamping_and_out_of_range(nfail)
    integer, intent(inout) :: nfail
    type(neq_abfe_config_type) :: cfg
    real(8) :: lr, le, lv

    cfg = neq_default_config()
    cfg%active = .true.
    cfg%restr = neq_channel_type(0.25_8, 0.75_8, 0.2_8, 0.6_8)

    call eval_neq_schedule(-5, 10, cfg, lr, le, lv)
    call check_close('clamp below step=0 restr', lr, 0.25_8, 1.0e-14_8, nfail)
    call check_close('clamp below step=0 elec',  le, 1.0_8,  1.0e-14_8, nfail)
    call check_close('clamp below step=0 vdw',   lv, 1.0_8,  1.0e-14_8, nfail)

    call eval_neq_schedule(15, 10, cfg, lr, le, lv)
    call check_close('clamp above step=N restr', lr, 0.75_8, 1.0e-14_8, nfail)
    call check_close('clamp above step=N elec',  le, 0.0_8,  1.0e-14_8, nfail)
    call check_close('clamp above step=N vdw',   lv, 0.0_8,  1.0e-14_8, nfail)

    ! Degenerate zero-width step at t0=t1=0.5
    cfg%elec = neq_channel_type(1.0_8, 0.0_8, 0.5_8, 0.5_8)
    call eval_neq_schedule(5, 10, cfg, lr, le, lv)
    call check_close('step function at t0', le, 1.0_8, 1.0e-14_8, nfail)
    call eval_neq_schedule(6, 10, cfg, lr, le, lv)
    call check_close('step function after t0', le, 0.0_8, 1.0e-14_8, nfail)
  end subroutine test_clamping_and_out_of_range

  subroutine test_coupled_lambda_mode(nfail)
    integer, intent(inout) :: nfail
    type(neq_abfe_config_type) :: cfg
    integer :: step
    real(8) :: lr, le, lv

    cfg = neq_default_config()
    cfg%active = .true.
    cfg%coupled_lambda = .true.
    cfg%vdw = neq_channel_type(1.0_8, 0.0_8, 0.0_8, 1.0_8)

    do step = 0, 10
      call eval_neq_schedule(step, 10, cfg, lr, le, lv)
      call check_close('coupled elec==vdw', le, lv, 0.0_8, nfail)
      call check_close('coupled linear', lv, 1.0_8 - real(step, 8) / 10.0_8, 1.0e-14_8, nfail)
    end do
  end subroutine test_coupled_lambda_mode

  subroutine test_config_validation(nfail)
    integer, intent(inout) :: nfail
    type(neq_abfe_config_type) :: cfg
    logical :: ok
    character(len=128) :: errmsg

    cfg = neq_default_config()
    cfg%active = .true.
    call validate_neq_config(cfg, ok, errmsg)
    if (.not. ok) then
      write(*,'(a)') 'FAIL valid default config rejected: '//trim(errmsg)
      nfail = nfail + 1
    end if

    cfg%vdw%t0 = 0.8_8
    cfg%vdw%t1 = 0.2_8
    call validate_neq_config(cfg, ok, errmsg)
    if (ok) then
      write(*,'(a)') 'FAIL t0 > t1 accepted'
      nfail = nfail + 1
    end if

    cfg = neq_default_config()
    cfg%work_interval = 0
    call validate_neq_config(cfg, ok, errmsg)
    if (ok) then
      write(*,'(a)') 'FAIL work_interval=0 accepted'
      nfail = nfail + 1
    end if
  end subroutine test_config_validation

end program test_neq_abfe
