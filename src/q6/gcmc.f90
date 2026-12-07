!------------------------------------------------------------------------------!
!  Active-Site Grand Canonical Monte Carlo (GCMC) water insertion/deletion     !
!  module for Q6.                                                              !
!------------------------------------------------------------------------------!
module gcmc
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sizes
  use misc
  use prmfile
  use topo
  use nrgy
  use qatom
  use qsoftcore
  use mpiglob

  implicit none
  private

  real(8), parameter :: GCMC_PI                    = 3.14159265358979323846_8
  real(8), parameter :: GCMC_BOLTZ_F64             = 0.001986_8
  real(8), parameter :: BULK_WATER_NUMBER_DENSITY  = 0.0333287_8
  real(8), parameter :: TIP3P_CALIBRATED_MU_EX_300K= -6.14_8
  real(8), parameter :: OPC3_CALIBRATED_MU_EX_300K = -7.26_8
  integer, parameter :: VDW_GEOMETRIC_LOCAL  = 1
  integer, parameter :: VDW_ARITHMETIC_LOCAL = 2
  integer, parameter :: SC_BEUTLER_LOCAL     = 1

  ! Public configuration & state
  logical, public               :: gcmc_enabled = .false.
  real(8), public               :: gcmc_center(3) = 0.0_8
  logical, public               :: gcmc_has_center = .false.
  real(8), public               :: gcmc_radius = 0.0_8
  real(8), public               :: gcmc_adams_b = 0.0_8
  logical, public               :: gcmc_has_adams_b = .false.
  logical, private              :: gcmc_adams_b_resolved = .false.
  character(len=16), public     :: gcmc_water_model = 'TOPOLOGY'
  integer, public               :: gcmc_trials_per_cycle = 10
  integer, public               :: gcmc_cycle_interval = 100
  integer, public               :: gcmc_seed = 12345
  integer, public               :: gcmc_n_ghost = 0
  integer, public               :: gcmc_n_init_active = 0
  integer, public               :: gcmc_ghost_start = 1

  logical, allocatable, public  :: gcmc_active(:)
  logical, allocatable, public  :: gcmc_is_ghost(:)

  integer, public               :: gcmc_dof_per_wat = 6
  integer, public               :: gcmc_ndegf_base = 0
  integer, public               :: gcmc_ndegfree_base = 0
  integer, public               :: gcmc_ndegf_solv_base = 0
  integer, public               :: gcmc_ndegfree_solv_base = 0
  real(8), public               :: gcmc_group_solv_base = 0.0_8

  integer, public               :: gcmc_ins_tries = 0
  integer, public               :: gcmc_ins_acc = 0
  integer, public               :: gcmc_del_tries = 0
  integer, public               :: gcmc_del_acc = 0
  integer, public               :: gcmc_cycle_count = 0
  real(8), public               :: gcmc_nin_sum = 0.0_8

  ! Water template geometry in O-centered local frame
  real(8), private              :: gcmc_d_oh = 0.9572_8
  real(8), private              :: gcmc_d_hh = 1.5139_8
  real(8), private              :: gcmc_h1_loc(3) = 0.0_8
  real(8), private              :: gcmc_h2_loc(3) = 0.0_8
  integer(int64), private       :: gcmc_rng(4) = (/ 1_int64, 2_int64, 3_int64, 4_int64 /)

  public :: parse_gcmc_section
  public :: gcmc_calibrated_adams_b
  public :: gcmc_init
  public :: gcmc_park_inactive
  public :: gcmc_shutdown
  public :: gcmc_atom_active
  public :: gcmc_active_ghost_count
  public :: gcmc_inactive_count
  public :: gcmc_count_in_sphere
  public :: gcmc_set_dof_baselines
  public :: gcmc_update_dofs
  public :: gcmc_cycle
  public :: gcmc_write_restart
  public :: gcmc_read_restart
  public :: gcmc_report_summary

contains

  !-----------------------------------------------------------------------------
  ! Deterministic 64-bit xoshiro256** PRNG seeded via SplitMix64
  !-----------------------------------------------------------------------------
  subroutine gcmc_seed_rng(seed_in)
    integer, intent(in) :: seed_in
    integer(int64) :: z, s
    integer :: i

    s = int(seed_in, int64)
    if (s == 0_int64) s = 987654321_int64
    do i = 1, 4
      s = s + int(z'9E3779B97F4A7C15', int64)
      z = s
      z = ieor(z, ishft(z, -30)) * int(z'BF58476D1CE4E5B9', int64)
      z = ieor(z, ishft(z, -27)) * int(z'94D049BB133111EB', int64)
      z = ieor(z, ishft(z, -31))
      if (z == 0_int64) z = int(i, int64)
      gcmc_rng(i) = z
    end do
  end subroutine gcmc_seed_rng

  integer(int64) function rotl64(x_in, k)
    integer(int64), intent(in) :: x_in
    integer, intent(in) :: k
    rotl64 = ior(ishft(x_in, k), ishft(x_in, -(64 - k)))
  end function rotl64

  real(8) function gcmc_rand()
    integer(int64) :: res, t
    real(8), parameter :: inv_53 = 1.0_8 / 9007199254740992.0_8

    res = rotl64(gcmc_rng(2) * 5_int64, 7) * 9_int64
    t = ishft(gcmc_rng(2), 17)
    gcmc_rng(3) = ieor(gcmc_rng(3), gcmc_rng(1))
    gcmc_rng(4) = ieor(gcmc_rng(4), gcmc_rng(2))
    gcmc_rng(2) = ieor(gcmc_rng(2), gcmc_rng(3))
    gcmc_rng(1) = ieor(gcmc_rng(1), gcmc_rng(4))
    gcmc_rng(3) = ieor(gcmc_rng(3), t)
    gcmc_rng(4) = rotl64(gcmc_rng(4), 45)

    ! Extract top 53 bits as unsigned in [0, 1)
    gcmc_rand = real(ishft(res, -11), 8) * inv_53
    if (gcmc_rand < 0.0_8) gcmc_rand = gcmc_rand + 1.0_8
  end function gcmc_rand

  real(8) function gcmc_randn()
    real(8) :: u1, u2
    u1 = max(1.0e-15_8, gcmc_rand())
    u2 = gcmc_rand()
    gcmc_randn = sqrt(-2.0_8 * log(u1)) * cos(2.0_8 * GCMC_PI * u2)
  end function gcmc_randn

  !-----------------------------------------------------------------------------
  ! Calibrated Adams B = mu_ex / (k_B * T) + ln(rho_0 * V)
  !-----------------------------------------------------------------------------
  real(8) function gcmc_calibrated_adams_b(model_name, temp_k, radius_a)
    character(len=*), intent(in) :: model_name
    real(8), intent(in) :: temp_k, radius_a
    real(8) :: mu_ex, vol_a3, beta_f64

    select case (trim(adjustl(model_name)))
    case ('TIP3P', 'TIP3')
      mu_ex = TIP3P_CALIBRATED_MU_EX_300K
    case ('OPC3')
      mu_ex = OPC3_CALIBRATED_MU_EX_300K
    case default
      mu_ex = 0.0_8
    end select
    vol_a3 = (4.0_8 / 3.0_8) * GCMC_PI * (radius_a ** 3)
    beta_f64 = 1.0_8 / (GCMC_BOLTZ_F64 * temp_k)
    gcmc_calibrated_adams_b = beta_f64 * mu_ex + log(BULK_WATER_NUMBER_DENSITY * vol_a3)
  end function gcmc_calibrated_adams_b

  !-----------------------------------------------------------------------------
  ! Parse optional [GCMC] section from qdyn input file
  !-----------------------------------------------------------------------------
  subroutine parse_gcmc_section(infilename, ok)
    character(len=*), intent(in) :: infilename
    logical, intent(inout) :: ok
    character(len=256) :: line, wmodel
    integer :: ios

    gcmc_enabled = .false.
    gcmc_has_center = .false.
    gcmc_center(:) = 0.0_8
    gcmc_radius = 0.0_8
    gcmc_adams_b = 0.0_8
    gcmc_has_adams_b = .false.
    gcmc_adams_b_resolved = .false.
    gcmc_water_model = 'TOPOLOGY'
    gcmc_trials_per_cycle = 10
    gcmc_cycle_interval = 100
    gcmc_seed = 12345
    gcmc_n_ghost = 0
    gcmc_n_init_active = 0

    if (.not. prm_open_section('gcmc', infilename)) then
      return
    end if

    if (.not. prm_get_logical_by_key('gcmc', gcmc_enabled, .false.)) then
      write(*,'(a)') '>>> ERROR: [GCMC] gcmc must be on or off.'
      ok = .false.
      return
    end if

    if (.not. gcmc_enabled) then
      write(*,'(a)') 'GCMC                = off'
      return
    end if

    if (prm_get_line_by_key('center', line)) then
      read(line, *, iostat=ios) gcmc_center(1), gcmc_center(2), gcmc_center(3)
      if (ios /= 0) then
        write(*,'(a)') '>>> ERROR: [GCMC] center must be three floating-point coordinates (x y z).'
        ok = .false.
      else
        gcmc_has_center = .true.
      end if
    end if

    if (.not. prm_get_real8_by_key('radius', gcmc_radius)) then
      write(*,'(a)') '>>> ERROR: [GCMC] radius must be specified when gcmc is on.'
      ok = .false.
    else if (gcmc_radius <= 0.0_8) then
      write(*,'(a)') '>>> ERROR: [GCMC] radius must be > 0.'
      ok = .false.
    end if

    if (prm_get_line_by_key('adams_b', line)) then
      if (.not. prm_get_real8_by_key('adams_b', gcmc_adams_b)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid adams_b.'
        ok = .false.
      else
        gcmc_has_adams_b = .true.
        gcmc_adams_b_resolved = .true.
      end if
    end if

    if (prm_get_line_by_key('trials_per_cycle', line)) then
      if (.not. prm_get_integer_by_key('trials_per_cycle', gcmc_trials_per_cycle)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid trials_per_cycle.'
        ok = .false.
      end if
    else if (prm_get_line_by_key('moves_per_step', line)) then
      if (.not. prm_get_integer_by_key('moves_per_step', gcmc_trials_per_cycle)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid moves_per_step.'
        ok = .false.
      end if
    else
      gcmc_trials_per_cycle = 10
    end if
    if (gcmc_trials_per_cycle < 0) then
      write(*,'(a)') '>>> ERROR: [GCMC] trials_per_cycle must be >= 0.'
      ok = .false.
    end if

    if (prm_get_line_by_key('cycle_interval', line)) then
      if (.not. prm_get_integer_by_key('cycle_interval', gcmc_cycle_interval)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid cycle_interval.'
        ok = .false.
      end if
    else if (prm_get_line_by_key('trial_interval', line)) then
      if (.not. prm_get_integer_by_key('trial_interval', gcmc_cycle_interval)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid trial_interval.'
        ok = .false.
      end if
    else
      gcmc_cycle_interval = 100
    end if
    if (gcmc_cycle_interval < 1) then
      write(*,'(a)') '>>> ERROR: [GCMC] cycle_interval must be >= 1.'
      ok = .false.
    end if

    if (prm_get_line_by_key('gcmc_seed', line)) then
      if (.not. prm_get_integer_by_key('gcmc_seed', gcmc_seed)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid gcmc_seed.'
        ok = .false.
      end if
    else if (prm_get_line_by_key('seed', line)) then
      if (.not. prm_get_integer_by_key('seed', gcmc_seed)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid seed.'
        ok = .false.
      end if
    else
      gcmc_seed = 12345
    end if

    if (.not. prm_get_integer_by_key('n_ghost', gcmc_n_ghost, 0)) then
      write(*,'(a)') '>>> ERROR: [GCMC] invalid n_ghost.'
      ok = .false.
    else if (gcmc_n_ghost <= 0) then
      write(*,'(a)') '>>> ERROR: [GCMC] n_ghost must be > 0 when gcmc is on.'
      ok = .false.
    end if

    if (prm_get_line_by_key('n_init_active', line)) then
      if (.not. prm_get_integer_by_key('n_init_active', gcmc_n_init_active)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid n_init_active.'
        ok = .false.
      end if
    else if (prm_get_line_by_key('initial_active', line)) then
      if (.not. prm_get_integer_by_key('initial_active', gcmc_n_init_active)) then
        write(*,'(a)') '>>> ERROR: [GCMC] invalid initial_active.'
        ok = .false.
      end if
    else
      gcmc_n_init_active = 0
    end if
    if (gcmc_n_init_active < 0 .or. gcmc_n_init_active > gcmc_n_ghost) then
      write(*,'(a)') '>>> ERROR: [GCMC] n_init_active must be in [0, n_ghost].'
      ok = .false.
    end if

    if (prm_get_string_by_key('water_model', wmodel)) then
      call upcase(wmodel)
      select case (trim(adjustl(wmodel)))
      case ('TIP3P', 'TIP3')
        gcmc_water_model = 'TIP3P'
      case ('OPC3')
        gcmc_water_model = 'OPC3'
      case default
        write(*,'(a,a)') '>>> ERROR: [GCMC] unknown water_model (expected TIP3P or OPC3): ', trim(adjustl(wmodel))
        ok = .false.
      end select
    end if

    write(*,'(a)') 'GCMC                = on'
    if (gcmc_has_center) then
      write(*,'(a,3f10.3)') 'GCMC sphere center  =', gcmc_center(1:3)
    else
      write(*,'(a)') 'GCMC sphere center  = default (solvent/box center)'
    end if
    write(*,'(a,f10.3)') 'GCMC radius (A)     =', gcmc_radius
    if (trim(gcmc_water_model) /= 'TOPOLOGY') then
      write(*,'(a,a)')   'GCMC water model    = ', trim(gcmc_water_model)
    end if
    if (gcmc_has_adams_b) then
      write(*,'(a,f10.4)') 'GCMC Adams B        =', gcmc_adams_b
    else if (trim(gcmc_water_model) == 'TIP3P' .or. trim(gcmc_water_model) == 'OPC3') then
      write(*,'(a,a,a)')   'GCMC Adams B        = auto (calibrated ', trim(gcmc_water_model), ' at runtime temperature)'
    else
      write(*,'(a,f10.4)') 'GCMC Adams B        =', gcmc_adams_b
    end if
    write(*,'(a,i10)')   'GCMC trials/cycle   =', gcmc_trials_per_cycle
    write(*,'(a,i10)')   'GCMC cycle interval =', gcmc_cycle_interval
    write(*,'(a,i10)')   'GCMC seed           =', gcmc_seed
    write(*,'(a,i10)')   'GCMC n_ghost        =', gcmc_n_ghost
    write(*,'(a,i10)')   'GCMC n_init_active  =', gcmc_n_init_active
  end subroutine parse_gcmc_section

  !-----------------------------------------------------------------------------
  ! Initialize GCMC water masks and template geometry (rank 0 before init_nodes)
  !-----------------------------------------------------------------------------
  subroutine gcmc_init(nwat, x, v, d, ok, err_msg)
    integer, intent(in) :: nwat
    real(8), intent(inout) :: x(:), v(:), d(:)
    logical, intent(out) :: ok
    character(len=*), intent(out) :: err_msg
    integer :: iw, ia, i3, b, ang_idx, o_atom, h1_atom, h2_atom
    real(8) :: d1, d2, d3, hy, ang0, v1(3), v2(3), v3(3)

    ok = .true.
    err_msg = ''
    if (allocated(gcmc_active)) deallocate(gcmc_active)
    if (allocated(gcmc_is_ghost)) deallocate(gcmc_is_ghost)
    allocate(gcmc_active(max(1, nwat)), gcmc_is_ghost(max(1, nwat)))

    if (.not. gcmc_enabled) then
      gcmc_active(:) = .true.
      gcmc_is_ghost(:) = .false.
      gcmc_ghost_start = nwat + 1
      return
    end if

    if (nwat <= 0) then
      ok = .false.
      err_msg = 'GCMC requires explicit solvent molecules in topology'
      return
    end if
    if (solvent_type == SOLVENT_GENERAL) then
      ok = .false.
      err_msg = 'GCMC requires 3-site water solvent topology'
      return
    end if
    if (gcmc_n_ghost > nwat) then
      ok = .false.
      err_msg = 'GCMC n_ghost exceeds total solvent molecule count nwat'
      return
    end if

    if (.not. gcmc_has_center) then
      if (use_PBC) then
        gcmc_center(:) = boxcenter(:)
      else
        gcmc_center(:) = xwcent(:)
      end if
    end if

    gcmc_ghost_start = nwat - gcmc_n_ghost + 1
    gcmc_is_ghost(:) = .false.
    gcmc_is_ghost(gcmc_ghost_start:nwat) = .true.

    gcmc_active(:) = .true.
    do iw = gcmc_ghost_start, nwat
      ia = nat_solute + 3*(iw - 1) + 1
      ! Ensure ghost reservoir waters are never treated as frozen boundary excl atoms.
      if (.not. use_PBC) then
        if (excl(ia)) nexats = nexats - 1
        if (excl(ia+1)) nexats = nexats - 1
        if (excl(ia+2)) nexats = nexats - 1
        excl(ia:ia+2) = .false.
      end if
      if (iw - gcmc_ghost_start + 1 > gcmc_n_init_active) then
        gcmc_active(iw) = .false.
      end if
    end do

    ! Determine rigid water template distances d_oh and d_hh from first water
    o_atom  = nat_solute + 1
    h1_atom = o_atom + 1
    h2_atom = o_atom + 2
    d1 = 0.0_8
    d2 = 0.0_8
    d3 = 0.0_8
    do b = 1, nbonds
      if (bnd(b)%cod <= 0) cycle
      if ((bnd(b)%i == o_atom .and. bnd(b)%j == h1_atom) .or. &
          (bnd(b)%i == h1_atom .and. bnd(b)%j == o_atom)) then
        d1 = bondlib(bnd(b)%cod)%bnd0
      else if ((bnd(b)%i == o_atom .and. bnd(b)%j == h2_atom) .or. &
               (bnd(b)%i == h2_atom .and. bnd(b)%j == o_atom)) then
        d2 = bondlib(bnd(b)%cod)%bnd0
      else if ((bnd(b)%i == h1_atom .and. bnd(b)%j == h2_atom) .or. &
               (bnd(b)%i == h2_atom .and. bnd(b)%j == h1_atom)) then
        d3 = bondlib(bnd(b)%cod)%bnd0
      end if
    end do

    if (d1 > 0.0_8 .and. d2 > 0.0_8 .and. d3 <= 0.0_8) then
      do ang_idx = 1, nangles
        if (ang(ang_idx)%cod <= 0) cycle
        if ((ang(ang_idx)%i == h1_atom .and. ang(ang_idx)%j == o_atom .and. ang(ang_idx)%k == h2_atom) .or. &
            (ang(ang_idx)%i == h2_atom .and. ang(ang_idx)%j == o_atom .and. ang(ang_idx)%k == h1_atom)) then
          ang0 = anglib(ang(ang_idx)%cod)%ang0
          d3 = 2.0_8 * (0.5_8*(d1 + d2)) * sin(0.5_8 * ang0)
          exit
        end if
      end do
    end if

    if (d1 <= 0.0_8 .or. d2 <= 0.0_8 .or. d3 <= 0.0_8) then
      i3 = 3*(o_atom - 1)
      v1 = xtop(i3+4:i3+6) - xtop(i3+1:i3+3)
      v2 = xtop(i3+7:i3+9) - xtop(i3+1:i3+3)
      v3 = xtop(i3+7:i3+9) - xtop(i3+4:i3+6)
      d1 = sqrt(dot_product(v1, v1))
      d2 = sqrt(dot_product(v2, v2))
      d3 = sqrt(dot_product(v3, v3))
    end if

    gcmc_d_oh = 0.5_8 * (d1 + d2)
    gcmc_d_hh = d3
    hy = sqrt(max(1.0e-12_8, gcmc_d_oh*gcmc_d_oh - 0.25_8*gcmc_d_hh*gcmc_d_hh))
    gcmc_h1_loc = (/  0.5_8 * gcmc_d_hh, hy, 0.0_8 /)
    gcmc_h2_loc = (/ -0.5_8 * gcmc_d_hh, hy, 0.0_8 /)

    call gcmc_seed_rng(gcmc_seed)
    gcmc_adams_b_resolved = gcmc_has_adams_b
    gcmc_ins_tries = 0
    gcmc_ins_acc   = 0
    gcmc_del_tries = 0
    gcmc_del_acc   = 0
    gcmc_cycle_count = 0
    gcmc_nin_sum   = 0.0_8
  end subroutine gcmc_init

  !-----------------------------------------------------------------------------
  ! Park inactive waters in clean rigid geometry with zero velocity/force.
  ! Called after gcmc_read_restart so restart coordinates of active waters are
  ! never overwritten by gcmc_init.
  !-----------------------------------------------------------------------------
  subroutine gcmc_park_inactive(nwat, x, v, d)
    integer, intent(in) :: nwat
    real(8), intent(inout) :: x(:), v(:), d(:)
    integer :: iw, i3

    if (.not. gcmc_enabled) return
    do iw = 1, nwat
      if (.not. gcmc_active(iw)) then
        i3 = 3 * (nat_solute + 3*(iw - 1))
        x(i3+1:i3+3) = gcmc_center(1:3)
        x(i3+4:i3+6) = gcmc_center(1:3) + gcmc_h1_loc(1:3)
        x(i3+7:i3+9) = gcmc_center(1:3) + gcmc_h2_loc(1:3)
        v(i3+1:i3+9) = 0.0_8
        d(i3+1:i3+9) = 0.0_8
      end if
    end do
  end subroutine gcmc_park_inactive

  subroutine gcmc_shutdown()
    if (allocated(gcmc_active)) deallocate(gcmc_active)
    if (allocated(gcmc_is_ghost)) deallocate(gcmc_is_ghost)
  end subroutine gcmc_shutdown

  pure logical function gcmc_atom_active(ia)
    integer, intent(in) :: ia
    integer :: iw
    if (.not. gcmc_enabled) then
      gcmc_atom_active = .true.
      return
    end if
    if (ia <= nat_solute) then
      gcmc_atom_active = .true.
    else
      iw = (ia - nat_solute - 1) / 3 + 1
      gcmc_atom_active = gcmc_active(iw)
    end if
  end function gcmc_atom_active

  integer function gcmc_active_ghost_count(nwat)
    integer, intent(in) :: nwat
    integer :: iw
    gcmc_active_ghost_count = 0
    if (.not. gcmc_enabled) return
    do iw = gcmc_ghost_start, nwat
      if (gcmc_active(iw)) gcmc_active_ghost_count = gcmc_active_ghost_count + 1
    end do
  end function gcmc_active_ghost_count

  integer function gcmc_inactive_count(nwat)
    integer, intent(in) :: nwat
    integer :: iw
    gcmc_inactive_count = 0
    if (.not. gcmc_enabled) return
    do iw = 1, nwat
      if (.not. gcmc_active(iw)) gcmc_inactive_count = gcmc_inactive_count + 1
    end do
  end function gcmc_inactive_count

  integer function gcmc_count_in_sphere(nwat, x)
    integer, intent(in) :: nwat
    real(8), intent(in) :: x(:)
    integer :: iw, o_atom, o3
    real(8) :: dx, dy, dz, r2, rg2

    gcmc_count_in_sphere = 0
    if (.not. gcmc_enabled) return
    rg2 = gcmc_radius * gcmc_radius
    do iw = 1, nwat
      if (.not. gcmc_active(iw)) cycle
      o_atom = nat_solute + 3*(iw - 1) + 1
      if (.not. use_PBC .and. excl(o_atom)) cycle
      o3 = 3*(o_atom - 1)
      dx = x(o3+1) - gcmc_center(1)
      dy = x(o3+2) - gcmc_center(2)
      dz = x(o3+3) - gcmc_center(3)
      if (use_PBC) then
        dx = dx - boxlength(1)*nint(dx*inv_boxl(1))
        dy = dy - boxlength(2)*nint(dy*inv_boxl(2))
        dz = dz - boxlength(3)*nint(dz*inv_boxl(3))
      end if
      r2 = dx*dx + dy*dy + dz*dz
      if (r2 <= rg2) gcmc_count_in_sphere = gcmc_count_in_sphere + 1
    end do
  end function gcmc_count_in_sphere

  subroutine gcmc_set_dof_baselines(ndegf_in, ndegfree_in, ndegf_solv_in, ndegfree_solv_in, dof_per_wat)
    integer, intent(in) :: ndegf_in, ndegfree_in, ndegf_solv_in, ndegfree_solv_in, dof_per_wat
    gcmc_ndegf_base = ndegf_in
    gcmc_ndegfree_base = ndegfree_in
    gcmc_ndegf_solv_base = ndegf_solv_in
    gcmc_ndegfree_solv_base = ndegfree_solv_in
    gcmc_dof_per_wat = dof_per_wat
  end subroutine gcmc_set_dof_baselines

  subroutine gcmc_update_dofs(nwat, ndegf_out, ndegfree_out, ndegf_solv_out, ndegfree_solv_out)
    integer, intent(in) :: nwat
    integer, intent(inout) :: ndegf_out, ndegfree_out, ndegf_solv_out, ndegfree_solv_out
    integer :: n_inact

    if (.not. gcmc_enabled) return
    n_inact = gcmc_inactive_count(nwat)
    ndegf_out        = max(0, gcmc_ndegf_base      - n_inact * gcmc_dof_per_wat)
    ndegfree_out     = max(0, gcmc_ndegfree_base   - n_inact * gcmc_dof_per_wat)
    ndegf_solv_out   = max(0, gcmc_ndegf_solv_base - n_inact * gcmc_dof_per_wat)
    ndegfree_solv_out= max(0, gcmc_ndegfree_solv_base - n_inact * gcmc_dof_per_wat)
  end subroutine gcmc_update_dofs

  !-----------------------------------------------------------------------------
  ! Generate uniform position inside B(gcmc_center, gcmc_radius) and uniform
  ! orientation via random unit quaternion (Shoemake 1992).
  !-----------------------------------------------------------------------------
  subroutine gcmc_propose_water(wx)
    real(8), intent(out) :: wx(9)
    real(8) :: u, r, cos_t, sin_t, phi, rc(3)
    real(8) :: u1, u2, u3, s1, s2, t1, t2
    real(8) :: q0, q1, q2, q3, rot(3,3)

    u = gcmc_rand()
    r = gcmc_radius * (u ** (1.0_8 / 3.0_8))
    cos_t = 2.0_8 * gcmc_rand() - 1.0_8
    sin_t = sqrt(max(0.0_8, 1.0_8 - cos_t * cos_t))
    phi = 2.0_8 * GCMC_PI * gcmc_rand()
    rc(1) = gcmc_center(1) + r * sin_t * cos(phi)
    rc(2) = gcmc_center(2) + r * sin_t * sin(phi)
    rc(3) = gcmc_center(3) + r * cos_t

    u1 = gcmc_rand()
    u2 = gcmc_rand()
    u3 = gcmc_rand()
    s1 = sqrt(max(0.0_8, 1.0_8 - u1))
    s2 = sqrt(max(0.0_8, u1))
    t1 = 2.0_8 * GCMC_PI * u2
    t2 = 2.0_8 * GCMC_PI * u3
    q0 = s1 * sin(t1)
    q1 = s1 * cos(t1)
    q2 = s2 * sin(t2)
    q3 = s2 * cos(t2)

    rot(1,1) = 1.0_8 - 2.0_8*(q2*q2 + q3*q3)
    rot(1,2) = 2.0_8*(q1*q2 - q0*q3)
    rot(1,3) = 2.0_8*(q1*q3 + q0*q2)
    rot(2,1) = 2.0_8*(q1*q2 + q0*q3)
    rot(2,2) = 1.0_8 - 2.0_8*(q1*q1 + q3*q3)
    rot(2,3) = 2.0_8*(q2*q3 - q0*q1)
    rot(3,1) = 2.0_8*(q1*q3 - q0*q2)
    rot(3,2) = 2.0_8*(q2*q3 + q0*q1)
    rot(3,3) = 1.0_8 - 2.0_8*(q1*q1 + q2*q2)

    wx(1:3) = rc(1:3)
    wx(4:6) = rc(1:3) + matmul(rot, gcmc_h1_loc)
    wx(7:9) = rc(1:3) + matmul(rot, gcmc_h2_loc)
  end subroutine gcmc_propose_water

  !-----------------------------------------------------------------------------
  ! Assign Maxwell-Boltzmann velocities at Temp0 and project internal rigid-body
  ! constraints if water is constrained.
  !-----------------------------------------------------------------------------
  subroutine gcmc_sample_water_velocities(iw, Temp0, boltz_in, winv, x, v, is_rigid)
    integer, intent(in) :: iw
    real(8), intent(in) :: Temp0, boltz_in
    real, intent(in) :: winv(:)
    real(8), intent(in) :: x(:)
    real(8), intent(inout) :: v(:)
    logical, intent(in) :: is_rigid

    integer :: ia, s, k, iter, a1, a2
    real(8) :: kT, sd, rij(3), vij(3), r2, dot_rv, inv_m1, inv_m2, lam
    integer :: pair_a(3), pair_b(3)

    kT = boltz_in * Temp0
    ia = nat_solute + 3*(iw - 1) + 1
    do s = 0, 2
      sd = sqrt(max(0.0_8, kT * dble(winv(ia + s))))
      do k = 1, 3
        v(3*(ia + s - 1) + k) = sd * gcmc_randn()
      end do
    end do

    if (.not. is_rigid) return

    pair_a = (/ ia,   ia,   ia+1 /)
    pair_b = (/ ia+1, ia+2, ia+2 /)
    do iter = 1, 8
      do s = 1, 3
        a1 = pair_a(s)
        a2 = pair_b(s)
        rij = x(3*a1-2:3*a1) - x(3*a2-2:3*a2)
        vij = v(3*a1-2:3*a1) - v(3*a2-2:3*a2)
        r2 = dot_product(rij, rij)
        if (r2 <= 1.0e-12_8) cycle
        inv_m1 = dble(winv(a1))
        inv_m2 = dble(winv(a2))
        dot_rv = dot_product(rij, vij)
        lam = dot_rv / (r2 * (inv_m1 + inv_m2))
        v(3*a1-2:3*a1) = v(3*a1-2:3*a1) - lam * inv_m1 * rij
        v(3*a2-2:3*a2) = v(3*a2-2:3*a2) + lam * inv_m2 * rij
      end do
    end do
  end subroutine gcmc_sample_water_velocities

  !-----------------------------------------------------------------------------
  ! Evaluate symmetric 2nd-order LRF Taylor energy between a trial water and
  ! another charge group (matching lrf_taylor + nbpwlist_lrf / nbwwlist_lrf).
  !-----------------------------------------------------------------------------
  subroutine gcmc_lrf_accum_site(dr, q, phi0, phi1, phi2)
    real(8), intent(in) :: dr(3), q
    real(8), intent(inout) :: phi0, phi1(3), phi2(9)
    real(8) :: r2, field0, field1

    r2 = dr(1)*dr(1) + dr(2)*dr(2) + dr(3)*dr(3)
    if (r2 <= 1.0e-12_8) return
    field0 = q / (r2 * sqrt(r2))
    phi0 = phi0 + field0 * r2
    phi1(1) = phi1(1) - field0 * dr(1)
    phi1(2) = phi1(2) - field0 * dr(2)
    phi1(3) = phi1(3) - field0 * dr(3)
    field1 = 3.0_8 * field0 / r2
    phi2(1) = phi2(1) + field1 * dr(1) * dr(1) - field0
    phi2(2) = phi2(2) + field1 * dr(1) * dr(2)
    phi2(3) = phi2(3) + field1 * dr(1) * dr(3)
    phi2(4) = phi2(4) + field1 * dr(2) * dr(1)
    phi2(5) = phi2(5) + field1 * dr(2) * dr(2) - field0
    phi2(6) = phi2(6) + field1 * dr(2) * dr(3)
    phi2(7) = phi2(7) + field1 * dr(3) * dr(1)
    phi2(8) = phi2(8) + field1 * dr(3) * dr(2)
    phi2(9) = phi2(9) + field1 * dr(3) * dr(3) - field0
  end subroutine gcmc_lrf_accum_site

  real(8) function gcmc_lrf_eval_pot(dr, phi0, phi1, phi2)
    real(8), intent(in) :: dr(3), phi0, phi1(3), phi2(9)
    gcmc_lrf_eval_pot = phi0 + phi1(1)*dr(1) + phi1(2)*dr(2) + phi1(3)*dr(3) &
      + 0.5_8 * ((phi2(1)*dr(1) + phi2(2)*dr(2) + phi2(3)*dr(3)) * dr(1) &
               + (phi2(4)*dr(1) + phi2(5)*dr(2) + phi2(6)*dr(3)) * dr(2) &
               + (phi2(7)*dr(1) + phi2(8)*dr(2) + phi2(9)*dr(3)) * dr(3))
  end function gcmc_lrf_eval_pot

  subroutine gcmc_lrf_solute_water(ig, wx, x, iqatom, crg_w, e_lrf)
    integer, intent(in) :: ig
    real(8), intent(in) :: wx(9), x(:), crg_w(3)
    integer(tiny), intent(in) :: iqatom(:)
    real(8), intent(out) :: e_lrf

    integer :: ia, i, i3, s, n_cg, isw
    real(8) :: cw(3), cb(3), bs(3), dr(3)
    real(8) :: phi0_w, phi1_w(3), phi2_w(9)
    real(8) :: phi0_b, phi1_b(3), phi2_b(9)

    e_lrf = 0.0_8
    n_cg = cgp(ig)%last - cgp(ig)%first + 1
    if (n_cg <= 0) return

    cw(1:3) = (wx(1:3) + wx(4:6) + wx(7:9)) / 3.0_8
    cb(:) = 0.0_8
    do ia = cgp(ig)%first, cgp(ig)%last
      i3 = 3 * cgpatom(ia) - 3
      cb(1:3) = cb(1:3) + x(i3+1:i3+3)
    end do
    cb(1:3) = cb(1:3) / real(n_cg, 8)

    ! 1. Partner solute CG -> trial water (expanded around cw)
    phi0_w = 0.0_8; phi1_w = 0.0_8; phi2_w = 0.0_8
    if (use_PBC) then
      isw = cgp(ig)%iswitch
      i3 = 3 * isw - 3
      bs(1) = boxlength(1) * nint((x(i3+1) - cw(1)) * inv_boxl(1))
      bs(2) = boxlength(2) * nint((x(i3+2) - cw(2)) * inv_boxl(2))
      bs(3) = boxlength(3) * nint((x(i3+3) - cw(3)) * inv_boxl(3))
    else
      bs = 0.0_8
    end if
    do ia = cgp(ig)%first, cgp(ig)%last
      i = cgpatom(ia)
      if (iqatom(i) /= 0) cycle
      i3 = 3 * i - 3
      dr(1:3) = (x(i3+1:i3+3) - bs(1:3)) - cw(1:3)
      call gcmc_lrf_accum_site(dr, dble(crg(i)), phi0_w, phi1_w, phi2_w)
    end do
    do s = 1, 3
      dr(1:3) = cw(1:3) - wx(3*s-2:3*s)
      e_lrf = e_lrf + 0.5_8 * crg_w(s) * gcmc_lrf_eval_pot(dr, phi0_w, phi1_w, phi2_w)
    end do

    ! 2. Trial water -> partner solute CG (expanded around cb)
    phi0_b = 0.0_8; phi1_b = 0.0_8; phi2_b = 0.0_8
    if (use_PBC) then
      bs(1) = boxlength(1) * nint((wx(1) - cb(1)) * inv_boxl(1))
      bs(2) = boxlength(2) * nint((wx(2) - cb(2)) * inv_boxl(2))
      bs(3) = boxlength(3) * nint((wx(3) - cb(3)) * inv_boxl(3))
    else
      bs = 0.0_8
    end if
    do s = 1, 3
      dr(1:3) = (wx(3*s-2:3*s) - bs(1:3)) - cb(1:3)
      call gcmc_lrf_accum_site(dr, crg_w(s), phi0_b, phi1_b, phi2_b)
    end do
    do ia = cgp(ig)%first, cgp(ig)%last
      i = cgpatom(ia)
      if (iqatom(i) /= 0) cycle
      i3 = 3 * i - 3
      dr(1:3) = cb(1:3) - x(i3+1:i3+3)
      e_lrf = e_lrf + 0.5_8 * dble(crg(i)) * gcmc_lrf_eval_pot(dr, phi0_b, phi1_b, phi2_b)
    end do
  end subroutine gcmc_lrf_solute_water

  subroutine gcmc_lrf_water_water(j3, wx, x, crg_w, e_lrf)
    integer, intent(in) :: j3
    real(8), intent(in) :: wx(9), x(:), crg_w(3)
    real(8), intent(out) :: e_lrf

    integer :: s
    real(8) :: cw(3), cb(3), bs(3), dr(3)
    real(8) :: phi0_w, phi1_w(3), phi2_w(9)
    real(8) :: phi0_b, phi1_b(3), phi2_b(9)

    e_lrf = 0.0_8
    cw(1:3) = (wx(1:3) + wx(4:6) + wx(7:9)) / 3.0_8
    cb(1:3) = (x(j3+1:j3+3) + x(j3+4:j3+6) + x(j3+7:j3+9)) / 3.0_8

    ! 1. Partner water jw -> trial water w (expanded around cw)
    phi0_w = 0.0_8; phi1_w = 0.0_8; phi2_w = 0.0_8
    if (use_PBC) then
      bs(1) = boxlength(1) * nint((x(j3+1) - cw(1)) * inv_boxl(1))
      bs(2) = boxlength(2) * nint((x(j3+2) - cw(2)) * inv_boxl(2))
      bs(3) = boxlength(3) * nint((x(j3+3) - cw(3)) * inv_boxl(3))
    else
      bs = 0.0_8
    end if
    do s = 1, 3
      dr(1:3) = (x(j3+3*s-2:j3+3*s) - bs(1:3)) - cw(1:3)
      call gcmc_lrf_accum_site(dr, crg_w(s), phi0_w, phi1_w, phi2_w)
    end do
    do s = 1, 3
      dr(1:3) = cw(1:3) - wx(3*s-2:3*s)
      e_lrf = e_lrf + 0.5_8 * crg_w(s) * gcmc_lrf_eval_pot(dr, phi0_w, phi1_w, phi2_w)
    end do

    ! 2. Trial water w -> partner water jw (expanded around cb)
    phi0_b = 0.0_8; phi1_b = 0.0_8; phi2_b = 0.0_8
    if (use_PBC) then
      bs(1) = boxlength(1) * nint((wx(1) - cb(1)) * inv_boxl(1))
      bs(2) = boxlength(2) * nint((wx(2) - cb(2)) * inv_boxl(2))
      bs(3) = boxlength(3) * nint((wx(3) - cb(3)) * inv_boxl(3))
    else
      bs = 0.0_8
    end if
    do s = 1, 3
      dr(1:3) = (wx(3*s-2:3*s) - bs(1:3)) - cb(1:3)
      call gcmc_lrf_accum_site(dr, crg_w(s), phi0_b, phi1_b, phi2_b)
    end do
    do s = 1, 3
      dr(1:3) = cb(1:3) - x(j3+3*s-2:j3+3*s)
      e_lrf = e_lrf + 0.5_8 * crg_w(s) * gcmc_lrf_eval_pot(dr, phi0_b, phi1_b, phi2_b)
    end do
  end subroutine gcmc_lrf_water_water

  !-----------------------------------------------------------------------------
  ! Evaluate exact single-water interaction energy with all active solute,
  ! active Q-atom (respecting current lambda & softcore), and active solvent.
  !-----------------------------------------------------------------------------
  subroutine gcmc_eval_water_energy(iw_self, wx, nwat, x, iqatom, ljcod, Rcpw, Rcww, Rcq, &
                                    use_LRF, RcLRF, iuse_switch_atom, lam, qeff, nl_softcore, &
                                    crg_ow, crg_hw, fk_wsphere, Dwmz, awmz, Tfree, boltz_in, dU, overlap)
    integer, intent(in) :: iw_self, nwat, iuse_switch_atom
    integer(tiny), intent(in) :: iqatom(:)
    integer, intent(in) :: ljcod(:,:)
    real(8), intent(in) :: wx(9), x(:), Rcpw, Rcww, Rcq, RcLRF
    real(8), intent(in) :: lam(:), qeff(:,:)
    logical, intent(in) :: use_LRF, nl_softcore
    real(8), intent(in) :: crg_ow, crg_hw, fk_wsphere, Dwmz, awmz, Tfree, boltz_in
    real(8), intent(out) :: dU
    logical, intent(out) :: overlap

    integer :: ig, ig_sw, ia, i, i3, jw, jO, j3, s, j_s, iq, istate, iLJ
    integer :: iac_w(3)
    real(8) :: crg_w(3)
    real(8) :: dx, dy, dz, r2, r, r6, r12, r6_hc, r6_sc, aLJ, bLJ, a_i, b_i, a_j, b_j
    real(8) :: boxsx, boxsy, boxsz
    real(8) :: rcpw2, rclrf2, rc_pw_eff2, rcww2, rc_ww_eff2, rcq2
    real(8) :: c12, c6, qq, rsc6, rsc2, rsc_lj, rsc_q, sig, sig6, e_lj, e_el, dv_dum
    real(8) :: decoup, inv_sqrt_kc, q_w_phys, q_q_phys, s_lj6, s_q2, s_lj, s_q
    real(8) :: shift_scaas, b_rad, db, fexp, e_lrf
    logical :: inside, inside_pw, ov_lj, ov_q, sc_on, do_lrf_only
    real(8), parameter :: r2_min_ov = 1.0e-12_8

    dU = 0.0_8
    overlap = .false.

    iac_w(1) = iac(nat_solute + 1)
    iac_w(2) = iac(nat_solute + 2)
    iac_w(3) = iac(nat_solute + 3)
    if (solvent_type == SOLVENT_SPC) then
      crg_w(1) = crg_ow
      crg_w(2) = crg_hw
      crg_w(3) = crg_hw
    else
      crg_w(1) = crg(nat_solute + 1)
      crg_w(2) = crg(nat_solute + 2)
      crg_w(3) = crg(nat_solute + 3)
    end if

    rcpw2 = Rcpw * Rcpw
    rcww2 = Rcww * Rcww
    rcq2  = Rcq  * Rcq
    rclrf2 = RcLRF * RcLRF
    if (use_LRF) then
      rc_pw_eff2 = max(rcpw2, rclrf2)
      rc_ww_eff2 = max(rcww2, rclrf2)
    else
      rc_pw_eff2 = rcpw2
      rc_ww_eff2 = rcww2
    end if

    ! 1. Solute - Water (p-w)
    do ig = 1, ncgp_solute
      ig_sw = cgp(ig)%iswitch
      if (.not. use_PBC .and. excl(ig_sw)) cycle

      i3 = 3*ig_sw - 3
      dx = x(i3+1) - wx(1)
      dy = x(i3+2) - wx(2)
      dz = x(i3+3) - wx(3)
      if (use_PBC) then
        boxsx = boxlength(1)*nint(dx*inv_boxl(1))
        boxsy = boxlength(2)*nint(dy*inv_boxl(2))
        boxsz = boxlength(3)*nint(dz*inv_boxl(3))
        dx = dx - boxsx
        dy = dy - boxsy
        dz = dz - boxsz
      else
        boxsx = 0.0_8
        boxsy = 0.0_8
        boxsz = 0.0_8
      end if

      r2 = dx*dx + dy*dy + dz*dz
      do_lrf_only = .false.
      if (iuse_switch_atom == 1) then
        if (r2 > rc_pw_eff2) cycle
        if (use_LRF .and. r2 > rcpw2) do_lrf_only = .true.
      else
        inside = .false.
        inside_pw = .false.
        do ia = cgp(ig)%first, cgp(ig)%last
          i = cgpatom(ia)
          j3 = 3*i - 3
          dx = (x(j3+1) - wx(1)) - boxsx
          dy = (x(j3+2) - wx(2)) - boxsy
          dz = (x(j3+3) - wx(3)) - boxsz
          r2 = dx*dx + dy*dy + dz*dz
          if (r2 <= rc_pw_eff2) then
            inside = .true.
            if (r2 <= rcpw2) then
              inside_pw = .true.
              exit
            end if
          end if
        end do
      if (.not. inside) cycle
      if (use_LRF .and. .not. inside_pw) do_lrf_only = .true.
      end if

      if (do_lrf_only) then
        call gcmc_lrf_solute_water(ig, wx, x, iqatom, crg_w, e_lrf)
        dU = dU + e_lrf
        cycle
      end if

      do ia = cgp(ig)%first, cgp(ig)%last
        i = cgpatom(ia)
        if (iqatom(i) /= 0) cycle
        i3 = 3*i - 3
        do s = 1, 3
          dx = (x(i3+1) - wx(3*s-2)) - boxsx
          dy = (x(i3+2) - wx(3*s-1)) - boxsy
          dz = (x(i3+3) - wx(3*s  )) - boxsz
          r2 = dx*dx + dy*dy + dz*dz
          if (r2 < r2_min_ov) then
            overlap = .true.
            return
          end if
          r = sqrt(r2)
          dU = dU + crg(i) * crg_w(s) / r
          iLJ = ljcod(iac(i), iac_w(s))
          a_i = iaclib(iac(i))%avdw(iLJ)
          b_i = iaclib(iac(i))%bvdw(iLJ)
          a_j = iaclib(iac_w(s))%avdw(iLJ)
          b_j = iaclib(iac_w(s))%bvdw(iLJ)
          if (ivdw_rule == VDW_GEOMETRIC_LOCAL) then
            r6 = 1.0_8 / (r2*r2*r2)
            dU = dU + (a_i*a_j)*(r6*r6) - (b_i*b_j)*r6
          else
            aLJ = a_i + a_j
            aLJ = aLJ*aLJ
            aLJ = aLJ*aLJ*aLJ
            bLJ = b_i * b_j
            r6 = 1.0_8 / (r2*r2*r2)
            dU = dU + bLJ*aLJ*aLJ*(r6*r6) - 2.0_8*bLJ*aLJ*r6
          end if
        end do
      end do
    end do

    ! 2. Water - Water (w-w)
    do jw = 1, nwat
      if (jw == iw_self) cycle
      if (.not. gcmc_active(jw)) cycle
      jO = nat_solute + 3*(jw - 1) + 1
      if (.not. use_PBC .and. excl(jO)) cycle
      j3 = 3*jO - 3

      dx = x(j3+1) - wx(1)
      dy = x(j3+2) - wx(2)
      dz = x(j3+3) - wx(3)
      if (use_PBC) then
        boxsx = boxlength(1)*nint(dx*inv_boxl(1))
        boxsy = boxlength(2)*nint(dy*inv_boxl(2))
        boxsz = boxlength(3)*nint(dz*inv_boxl(3))
        dx = dx - boxsx
        dy = dy - boxsy
        dz = dz - boxsz
      else
        boxsx = 0.0_8
        boxsy = 0.0_8
        boxsz = 0.0_8
      end if

      r2 = dx*dx + dy*dy + dz*dz
      if (r2 > rc_ww_eff2) cycle
      if (r2 < r2_min_ov) then
        overlap = .true.
        return
      end if
      do_lrf_only = (use_LRF .and. r2 > rcww2)

      if (do_lrf_only) then
        call gcmc_lrf_water_water(j3, wx, x, crg_w, e_lrf)
        dU = dU + e_lrf
        cycle
      end if

      do s = 1, 3
        do j_s = 1, 3
          dx = (x(j3 + 3*j_s - 2) - wx(3*s-2)) - boxsx
          dy = (x(j3 + 3*j_s - 1) - wx(3*s-1)) - boxsy
          dz = (x(j3 + 3*j_s    ) - wx(3*s  )) - boxsz
          r2 = dx*dx + dy*dy + dz*dz
          if (r2 < r2_min_ov) then
            overlap = .true.
            return
          end if
          r = sqrt(r2)
          dU = dU + crg_w(s) * crg_w(j_s) / r
          if (solvent_type == SOLVENT_SPC .and. (s /= 1 .or. j_s /= 1)) cycle
          iLJ = ljcod(iac_w(s), iac_w(j_s))
          a_i = iaclib(iac_w(s))%avdw(iLJ)
          b_i = iaclib(iac_w(s))%bvdw(iLJ)
          a_j = iaclib(iac_w(j_s))%avdw(iLJ)
          b_j = iaclib(iac_w(j_s))%bvdw(iLJ)
          r6 = 1.0_8 / (r2*r2*r2)
          if (ivdw_rule == VDW_GEOMETRIC_LOCAL) then
            dU = dU + (a_i*a_j)*(r6*r6) - (b_i*b_j)*r6
          else
            aLJ = a_i + a_j
            aLJ = aLJ*aLJ
            aLJ = aLJ*aLJ*aLJ
            bLJ = b_i * b_j
            dU = dU + bLJ*aLJ*aLJ*(r6*r6) - 2.0_8*bLJ*aLJ*r6
          end if
        end do
      end do
    end do

    ! 3. Q-atom - Water (q-w)
    if (nqat > 0) then
      if (use_PBC) then
        inside = .false.
        do iq = 1, nqat
          i3 = 3*iqseq(iq) - 3
          dx = wx(1) - x(i3+1)
          dy = wx(2) - x(i3+2)
          dz = wx(3) - x(i3+3)
          dx = dx - boxlength(1)*nint(dx*inv_boxl(1))
          dy = dy - boxlength(2)*nint(dy*inv_boxl(2))
          dz = dz - boxlength(3)*nint(dz*inv_boxl(3))
          if (dx*dx + dy*dy + dz*dz <= rcq2) then
            inside = .true.
            exit
          end if
        end do
      else
        dx = wx(1) - xpcent(1)
        dy = wx(2) - xpcent(2)
        dz = wx(3) - xpcent(3)
        boxsx = 0.0_8
        boxsy = 0.0_8
        boxsz = 0.0_8
        inside = (dx*dx + dy*dy + dz*dz <= rcq2)
      end if

      if (inside) then
        inv_sqrt_kc = 1.0_8 / sqrt(coulomb_constant)
        do iq = 1, nqat
          i = iqseq(iq)
          i3 = 3*i - 3
          if (use_PBC) then
            boxsx = boxlength(1)*nint((wx(1) - x(i3+1))*inv_boxl(1))
            boxsy = boxlength(2)*nint((wx(2) - x(i3+2))*inv_boxl(2))
            boxsz = boxlength(3)*nint((wx(3) - x(i3+3))*inv_boxl(3))
          end if
          do s = 1, 3
            if (solvent_type == SOLVENT_SPC) then
              ! Note: SPC H atoms have zero LJ, only O has LJ
            end if
            dx = (wx(3*s-2) - x(i3+1)) - boxsx
            dy = (wx(3*s-1) - x(i3+2)) - boxsy
            dz = (wx(3*s  ) - x(i3+3)) - boxsz
            r2 = dx*dx + dy*dy + dz*dz
            if (r2 < r2_min_ov) then
              overlap = .true.
              return
            end if
            r = sqrt(r2)
            r6_hc = r2*r2*r2

            do istate = 1, nstates
              if (lam(istate) <= 0.0_8) cycle
              qq = qeff(iq, istate) * crg_w(s)

              if (nl_softcore) then
                iLJ = ljcod(iac_w(s), iac(i))
                a_j = iaclib(iac_w(s))%avdw(iLJ)
                b_j = iaclib(iac_w(s))%bvdw(iLJ)
                a_i = qavdw(qiac(iq, istate), 1)
                b_i = qbvdw(qiac(iq, istate), 1)
                if (solvent_type == SOLVENT_SPC .and. s /= 1) then
                  c12 = 0.0_8
                  c6  = 0.0_8
                else if (ivdw_rule == VDW_GEOMETRIC_LOCAL) then
                  c12 = a_i * a_j
                  c6  = b_i * b_j
                else
                  aLJ = a_i + a_j
                  aLJ = aLJ*aLJ
                  aLJ = aLJ*aLJ*aLJ
                  bLJ = b_i * b_j
                  c12 = bLJ * aLJ * aLJ
                  c6  = 2.0_8 * bLJ * aLJ
                end if
                sc_on = softcore_enabled(iq, istate)
                decoup = max(0.0_8, 1.0_8 - lam(istate))
                if (c12 > 0.0_8 .and. c6 > 0.0_8) then
                  sig6 = c12 / c6
                  sig  = sig6 ** (1.0_8 / 6.0_8)
                else
                  sig6 = 0.0_8
                  sig  = 0.0_8
                end if
                if (softcore_method == SC_BEUTLER_LOCAL) then
                  rsc6 = merge(beutler_alpha_lj * decoup * decoup * sig6, 0.0_8, sc_on)
                  rsc2 = merge(beutler_alpha_c  * decoup * decoup,        0.0_8, sc_on)
                  call eval_beutler_lj_r6(c12, c6, rsc6, r2, e_lj, dv_dum, ov_lj)
                  call eval_beutler_coulomb_r2(qq, rsc2, r2, e_el, dv_dum, ov_q)
                else
                  rsc_lj = merge(gapsys_lj_radius(gapsys_alpha_lj, sig, decoup), 0.0_8, sc_on)
                  q_q_phys = qeff(iq, istate) * inv_sqrt_kc
                  q_w_phys = crg_w(s) * inv_sqrt_kc
                  rsc_q = merge(gapsys_coulomb_radius(gapsys_alpha_q, gapsys_sigma_q, q_q_phys, q_w_phys, decoup), &
                                0.0_8, sc_on)
                  call eval_gapsys_lj(c12, c6, rsc_lj, r2, e_lj, dv_dum, ov_lj)
                  call eval_gapsys_coulomb(qq, rsc_q, r2, e_el, dv_dum, ov_q)
                end if
                if (ov_lj .or. ov_q) then
                  overlap = .true.
                  return
                end if
                dU = dU + lam(istate) * (e_el + e_lj)
              else
                e_el = qq / r
                e_lj = 0.0_8
                if (.not. (solvent_type == SOLVENT_SPC .and. s /= 1)) then
                  iLJ = ljcod(iac_w(s), iac(i))
                  a_j = iaclib(iac_w(s))%avdw(iLJ)
                  b_j = iaclib(iac_w(s))%bvdw(iLJ)
                  if (.not. qvdw_flag) then
                    a_i = iaclib(iac(i))%avdw(iLJ)
                    b_i = iaclib(iac(i))%bvdw(iLJ)
                    r6_sc = r6_hc
                  else
                    a_i = qavdw(qiac(iq, istate), 1)
                    b_i = qbvdw(qiac(iq, istate), 1)
                    r6_sc = r6_hc + sc_lookup(iq, iac_w(s), istate)
                  end if
                  if (r6_sc <= 0.0_8) then
                    overlap = .true.
                    return
                  end if
                  if (ivdw_rule == VDW_GEOMETRIC_LOCAL) then
                    e_lj = (a_i*a_j)/(r6_sc*r6_sc) - (b_i*b_j)/r6_sc
                  else
                    aLJ = a_i + a_j
                    aLJ = aLJ*aLJ
                    aLJ = aLJ*aLJ*aLJ
                    bLJ = b_i * b_j
                    e_lj = (bLJ*aLJ*aLJ)/(r6_sc*r6_sc) - 2.0_8*(bLJ*aLJ)/r6_sc
                  end if
                end if
                dU = dU + lam(istate) * (e_el + e_lj)
              end if
            end do
          end do
        end do
      end if
    end if

    ! 4. SCAAS radial solvent boundary restraint (spherical mode only)
    if (.not. use_PBC .and. fk_wsphere > 0.0_8) then
      shift_scaas = sqrt(max(0.0_8, boltz_in * Tfree / fk_wsphere))
      dx = wx(1) - xwcent(1)
      dy = wx(2) - xwcent(2)
      dz = wx(3) - xwcent(3)
      b_rad = sqrt(dx*dx + dy*dy + dz*dz)
      db = b_rad - (rwat - shift_scaas)
      if (db > 0.0_8) then
        dU = dU + 0.5_8 * fk_wsphere * db * db - Dwmz
      else if (b_rad > 0.0_8) then
        fexp = exp(awmz * db)
        dU = dU + Dwmz * (fexp*fexp - 2.0_8*fexp)
      end if
    end if
  end subroutine gcmc_eval_water_energy

  !-----------------------------------------------------------------------------
  ! Execute one GCMC cycle (K Metropolis insertion/deletion trials on rank 0)
  !-----------------------------------------------------------------------------
  subroutine gcmc_cycle(istep, nwat, x, v, d, winv, iqatom, ljcod, Rcpw, Rcww, Rcq, use_LRF, RcLRF, &
                        iuse_switch_atom, lam, qeff, nl_softcore, crg_ow, crg_hw, &
                        fk_wsphere, Dwmz, awmz, Temp0, Tfree, boltz_in, is_rigid, any_accepted)
    integer, intent(in) :: istep, nwat, iuse_switch_atom
    integer(tiny), intent(in) :: iqatom(:)
    integer, intent(in) :: ljcod(:,:)
    real(8), intent(inout) :: x(:), v(:), d(:)
    real, intent(in) :: winv(:)
    real(8), intent(in) :: Rcpw, Rcww, Rcq, RcLRF, lam(:), qeff(:,:)
    logical, intent(in) :: use_LRF, nl_softcore, is_rigid
    real(8), intent(in) :: crg_ow, crg_hw, fk_wsphere, Dwmz, awmz, Temp0, Tfree, boltz_in
    logical, intent(out) :: any_accepted

    integer :: trial, iw, n_in, n_inact, o3, k, iw_target
    integer, allocatable :: in_list(:), inact_list(:)
    real(8) :: wx(9), dx, dy, dz, r2, rg2, dU, beta, log_acc
    logical :: do_insert, overlap, acc

    any_accepted = .false.
    if (.not. gcmc_enabled) return

    if (.not. gcmc_adams_b_resolved) then
      if (.not. gcmc_has_adams_b .and. &
          (trim(gcmc_water_model) == 'TIP3P' .or. trim(gcmc_water_model) == 'OPC3')) then
        gcmc_adams_b = gcmc_calibrated_adams_b(gcmc_water_model, Temp0, gcmc_radius)
        write(*,'(a,f10.4,a,a,a,f8.2,a)') 'GCMC resolved Adams B =', gcmc_adams_b, &
          ' (water_model=', trim(gcmc_water_model), ', Temp0=', Temp0, ' K)'
      end if
      gcmc_adams_b_resolved = .true.
    end if

    allocate(in_list(max(1, nwat)), inact_list(max(1, nwat)))
    rg2 = gcmc_radius * gcmc_radius
    beta = 1.0_8 / (boltz_in * Temp0)

    do trial = 1, gcmc_trials_per_cycle
      n_in = 0
      n_inact = 0
      do iw = 1, nwat
        if (gcmc_active(iw)) then
          k = nat_solute + 3*(iw - 1) + 1
          if (.not. use_PBC .and. excl(k)) cycle
          o3 = 3*(k - 1)
          dx = x(o3+1) - gcmc_center(1)
          dy = x(o3+2) - gcmc_center(2)
          dz = x(o3+3) - gcmc_center(3)
          if (use_PBC) then
            dx = dx - boxlength(1)*nint(dx*inv_boxl(1))
            dy = dy - boxlength(2)*nint(dy*inv_boxl(2))
            dz = dz - boxlength(3)*nint(dz*inv_boxl(3))
          end if
          r2 = dx*dx + dy*dy + dz*dz
          if (r2 <= rg2) then
            n_in = n_in + 1
            in_list(n_in) = iw
          end if
        else
          n_inact = n_inact + 1
          inact_list(n_inact) = iw
        end if
      end do

      do_insert = (gcmc_rand() < 0.5_8)
      if (do_insert) then
        gcmc_ins_tries = gcmc_ins_tries + 1
        if (n_inact > 0) then
          k = min(n_inact, int(gcmc_rand() * real(n_inact, 8)) + 1)
          iw_target = inact_list(k)
          call gcmc_propose_water(wx)
          call gcmc_eval_water_energy(0, wx, nwat, x, iqatom, ljcod, Rcpw, Rcww, Rcq, use_LRF, RcLRF, &
                                      iuse_switch_atom, lam, qeff, nl_softcore, crg_ow, crg_hw, &
                                      fk_wsphere, Dwmz, awmz, Tfree, boltz_in, dU, overlap)
          acc = .false.
          if (.not. overlap .and. ieee_is_finite(dU)) then
            log_acc = gcmc_adams_b - log(real(n_in + 1, 8)) - beta * dU
            if (log_acc >= 0.0_8) then
              acc = .true.
            else if (log_acc > -700.0_8) then
              acc = (gcmc_rand() < exp(log_acc))
            end if
          end if
          if (acc) then
            gcmc_ins_acc = gcmc_ins_acc + 1
            gcmc_active(iw_target) = .true.
            o3 = 3 * (nat_solute + 3*(iw_target - 1))
            x(o3+1:o3+9) = wx(1:9)
            d(o3+1:o3+9) = 0.0_8
            call gcmc_sample_water_velocities(iw_target, Temp0, boltz_in, winv, x, v, is_rigid)
            any_accepted = .true.
          end if
        end if
      else
        gcmc_del_tries = gcmc_del_tries + 1
        if (n_in > 0) then
          k = min(n_in, int(gcmc_rand() * real(n_in, 8)) + 1)
          iw_target = in_list(k)
          o3 = 3 * (nat_solute + 3*(iw_target - 1))
          wx(1:9) = x(o3+1:o3+9)
          call gcmc_eval_water_energy(iw_target, wx, nwat, x, iqatom, ljcod, Rcpw, Rcww, Rcq, use_LRF, RcLRF, &
                                      iuse_switch_atom, lam, qeff, nl_softcore, crg_ow, crg_hw, &
                                      fk_wsphere, Dwmz, awmz, Tfree, boltz_in, dU, overlap)
          dU = -dU
          acc = .false.
          if (.not. overlap .and. ieee_is_finite(dU)) then
            log_acc = log(real(n_in, 8)) - gcmc_adams_b - beta * dU
            if (log_acc >= 0.0_8) then
              acc = .true.
            else if (log_acc > -700.0_8) then
              acc = (gcmc_rand() < exp(log_acc))
            end if
          end if
          if (acc) then
            gcmc_del_acc = gcmc_del_acc + 1
            gcmc_active(iw_target) = .false.
            v(o3+1:o3+9) = 0.0_8
            d(o3+1:o3+9) = 0.0_8
            any_accepted = .true.
          end if
        end if
      end if
    end do

    n_in = gcmc_count_in_sphere(nwat, x)
    gcmc_cycle_count = gcmc_cycle_count + 1
    gcmc_nin_sum = gcmc_nin_sum + real(n_in, 8)

    write(*,'(a,i8,a,i6,a,i6,a,i6,a,i6,a,i6,a,i6)') &
      'GCMC step ', istep, ': N_in=', n_in, ' N_active_ghost=', gcmc_active_ghost_count(nwat), &
      ' ins=', gcmc_ins_acc, '/', gcmc_ins_tries, ' del=', gcmc_del_acc, '/', gcmc_del_tries

    deallocate(in_list, inact_list)
  end subroutine gcmc_cycle

  subroutine gcmc_write_restart(unit_num, nwat)
    integer, intent(in) :: unit_num, nwat
    if (.not. gcmc_enabled) return
    write(unit_num) -nwat, gcmc_n_ghost, gcmc_active(1:nwat), gcmc_rng
  end subroutine gcmc_write_restart

  subroutine gcmc_read_restart(unit_num, nwat)
    integer, intent(in) :: unit_num, nwat
    integer :: hdr, n_ghost_re, ios
    logical, allocatable :: act_re(:)

    if (.not. gcmc_enabled) return
    read(unit_num, iostat=ios) hdr
    if (ios /= 0) then
      write(*,'(a)') '>>> WARNING: No GCMC block in restart file; using n_init_active.'
      return
    end if
    if (hdr == -nwat) then
      allocate(act_re(max(1, nwat)))
      backspace(unit_num)
      read(unit_num, iostat=ios) hdr, n_ghost_re, act_re(1:nwat), gcmc_rng
      if (ios == 0) then
        gcmc_active(1:nwat) = act_re(1:nwat)
        write(*,'(a,i6)') 'Loaded GCMC restart state, active ghost waters = ', gcmc_active_ghost_count(nwat)
      end if
      deallocate(act_re)
    else if (hdr == gcmc_n_ghost) then
      allocate(act_re(max(1, gcmc_n_ghost)))
      backspace(unit_num)
      read(unit_num, iostat=ios) n_ghost_re, act_re(1:gcmc_n_ghost), gcmc_rng
      if (ios == 0) then
        gcmc_active(gcmc_ghost_start:nwat) = act_re(1:gcmc_n_ghost)
        write(*,'(a,i6)') 'Loaded GCMC restart state, active ghost waters = ', gcmc_active_ghost_count(nwat)
      end if
      deallocate(act_re)
    else
      write(*,'(a)') '>>> WARNING: Restart GCMC n_ghost/nwat mismatch; using n_init_active.'
    end if
  end subroutine gcmc_read_restart

  subroutine gcmc_report_summary(nwat)
    integer, intent(in) :: nwat
    real(8) :: mean_nin
    if (.not. gcmc_enabled) return
    if (gcmc_cycle_count > 0) then
      mean_nin = gcmc_nin_sum / real(gcmc_cycle_count, 8)
    else
      mean_nin = real(gcmc_n_init_active, 8)
    end if
    write(*,'(a,f10.4,a,i6,a,i6,a,i6,a,i6,a,i6)') &
      'GCMC summary: <N_in>=', mean_nin, ' final_active_ghost=', gcmc_active_ghost_count(nwat), &
      ' ins=', gcmc_ins_acc, '/', gcmc_ins_tries, ' del=', gcmc_del_acc, '/', gcmc_del_tries
  end subroutine gcmc_report_summary

end module gcmc
