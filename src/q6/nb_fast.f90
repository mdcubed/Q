!------------------------------------------------------------------------------!
!  nb_fast.f90 - Vectorized AVX-512 nonbonded & LRF kernels for Q6             !
!                                                                              !
!  Provides flat precomputed SoA pair buffers and chunked SIMD kernels         !
!  (double and mixed FP32/FP64 precision) for:                                 !
!    - nonbond_pp_fast      (solute-solute, spherical geometric/arithmetic VDW)!
!    - nonbond_pw_fast      (solute-solvent, spherical geometric/arithmetic VDW)!
!    - nonbond_ww_spc_fast  (SPC water-water, spherical geometric/arithmetic VDW)!
!    - lrf_taylor_fast      (compact active-atom LRF Taylor evaluation)        !
!------------------------------------------------------------------------------!
module nb_fast
  use sizes, only: ai, tiny, sp, dp
  use topo, only: iac_type, VDW_GEOMETRIC, VDW_ARITHMETIC
#ifdef _OPENMP
  use omp_lib
#endif
  implicit none

  integer, parameter :: NB_CHUNK = 64

  ! Nonbonded pair record (shared with md)
  type nb_type
    integer(AI)             :: i, j
    integer(TINY)           :: LJcod
    integer                 :: cgp_pair ! cgp_pair only used with periodic conditions
  end type nb_type

  ! LRF Taylor expansion record (shared with md)
  type lrf_type
    real(8)                 :: cgp_cent(3)
    real(8)                 :: phi0
    real(8)                 :: phi1(3)
    real(8)                 :: phi2(9)
    real(8)                 :: phi3(27)
  end type lrf_type

  ! ---------------------------------------------------------------------------
  ! Flat precomputed SoA buffers for PP (solute-solute)
  ! ---------------------------------------------------------------------------
  integer                   :: n_pp_fast = 0
  integer, allocatable      :: pp_i(:), pp_j(:)
  real(dp), allocatable     :: pp_a(:), pp_b(:), pp_q(:)
  real(sp), allocatable     :: pp_a_sp(:), pp_b_sp(:), pp_q_sp(:)

  ! ---------------------------------------------------------------------------
  ! Flat precomputed SoA buffers for PW (solute-solvent)
  ! ---------------------------------------------------------------------------
  integer                   :: n_pw_fast = 0
  integer, allocatable      :: pw_i(:), pw_j(:)
  real(dp), allocatable     :: pw_a(:), pw_b(:), pw_q(:)
  real(sp), allocatable     :: pw_a_sp(:), pw_b_sp(:), pw_q_sp(:)

  ! ---------------------------------------------------------------------------
  ! Flat CSR buffers for WW (water-water, eliminating nbww sentinel loop)
  ! ---------------------------------------------------------------------------
  integer                   :: n_ww_mols = 0
  integer                   :: n_ww_pairs = 0
  integer                   :: ww_iw_start = 1
  integer                   :: ww_iw_end = 0
  integer, allocatable      :: ww_start(:), ww_end(:), ww_j(:)

  real(dp)                  :: ww_A_OO = 0.0_dp, ww_B_OO = 0.0_dp
  real(dp)                  :: ww_qOO  = 0.0_dp, ww_qOH  = 0.0_dp, ww_qHH = 0.0_dp
  real(sp)                  :: ww_A_OO_sp = 0.0_sp, ww_B_OO_sp = 0.0_sp
  real(sp)                  :: ww_qOO_sp  = 0.0_sp, ww_qOH_sp  = 0.0_sp, ww_qHH_sp = 0.0_sp

  ! ---------------------------------------------------------------------------
  ! Compact active-atom list for LRF Taylor expansion
  ! ---------------------------------------------------------------------------
  integer                   :: n_lrf_atoms = 0
  integer, allocatable      :: lrf_atoms(:), lrf_ic(:)
  real(dp), allocatable     :: lrf_q(:)

#ifdef _OPENMP
  ! Reusable thread-private force accumulation buffer (nat3, nthreads)
  real(dp), allocatable     :: d_omp(:,:)
#endif

contains

  ! ---------------------------------------------------------------------------
  ! Deallocate all module buffers
  ! ---------------------------------------------------------------------------
  subroutine nb_fast_deallocate()
    integer :: st
    if (allocated(pp_i))      deallocate(pp_i, stat=st)
    if (allocated(pp_j))      deallocate(pp_j, stat=st)
    if (allocated(pp_a))      deallocate(pp_a, stat=st)
    if (allocated(pp_b))      deallocate(pp_b, stat=st)
    if (allocated(pp_q))      deallocate(pp_q, stat=st)
    if (allocated(pp_a_sp))   deallocate(pp_a_sp, stat=st)
    if (allocated(pp_b_sp))   deallocate(pp_b_sp, stat=st)
    if (allocated(pp_q_sp))   deallocate(pp_q_sp, stat=st)

    if (allocated(pw_i))      deallocate(pw_i, stat=st)
    if (allocated(pw_j))      deallocate(pw_j, stat=st)
    if (allocated(pw_a))      deallocate(pw_a, stat=st)
    if (allocated(pw_b))      deallocate(pw_b, stat=st)
    if (allocated(pw_q))      deallocate(pw_q, stat=st)
    if (allocated(pw_a_sp))   deallocate(pw_a_sp, stat=st)
    if (allocated(pw_b_sp))   deallocate(pw_b_sp, stat=st)
    if (allocated(pw_q_sp))   deallocate(pw_q_sp, stat=st)

    if (allocated(ww_start))  deallocate(ww_start, stat=st)
    if (allocated(ww_end))    deallocate(ww_end, stat=st)
    if (allocated(ww_j))      deallocate(ww_j, stat=st)

    if (allocated(lrf_atoms)) deallocate(lrf_atoms, stat=st)
    if (allocated(lrf_ic))    deallocate(lrf_ic, stat=st)
    if (allocated(lrf_q))     deallocate(lrf_q, stat=st)

#ifdef _OPENMP
    if (allocated(d_omp))     deallocate(d_omp, stat=st)
#endif

    n_pp_fast   = 0
    n_pw_fast   = 0
    n_ww_mols   = 0
    n_ww_pairs  = 0
    n_lrf_atoms = 0
  end subroutine nb_fast_deallocate

#ifdef _OPENMP
  subroutine ensure_omp_buffer(nat3, nthreads)
    integer, intent(in) :: nat3, nthreads
    if (.not. allocated(d_omp)) then
      allocate(d_omp(nat3, nthreads))
    else if (size(d_omp, 1) < nat3 .or. size(d_omp, 2) < nthreads) then
      deallocate(d_omp)
      allocate(d_omp(nat3, nthreads))
    end if
  end subroutine ensure_omp_buffer
#endif

  ! ---------------------------------------------------------------------------
  ! Populate flat precomputed SoA buffer for solute-solute pairs
  ! ---------------------------------------------------------------------------
  subroutine nb_fast_build_pp(nbpp, nbpp_pair, iac, iaclib, crg, el14_scale, &
                              mixed_prec, vdw_rule)
    type(nb_type), intent(in)   :: nbpp(:)
    integer, intent(in)         :: nbpp_pair
    integer(tiny), intent(in)   :: iac(:)
    type(iac_type), intent(in)  :: iaclib(:)
    real(dp), intent(in)        :: crg(:)
    real(dp), intent(in)        :: el14_scale
    logical, intent(in)         :: mixed_prec
    integer, intent(in), optional :: vdw_rule

    integer :: ip, i, j, iaci, iacj, ilj, cap, rule
    real(dp) :: qij, a6, bij

    rule = VDW_GEOMETRIC
    if (present(vdw_rule)) rule = vdw_rule

    n_pp_fast = nbpp_pair
    if (nbpp_pair <= 0) return

    if (.not. allocated(pp_i) .or. size(pp_i) < nbpp_pair) then
      cap = max(nbpp_pair, nbpp_pair + nbpp_pair / 4 + 64)
      if (allocated(pp_i)) deallocate(pp_i, pp_j, pp_a, pp_b, pp_q)
      allocate(pp_i(cap), pp_j(cap), pp_a(cap), pp_b(cap), pp_q(cap))
    end if

    if (mixed_prec) then
      if (.not. allocated(pp_a_sp) .or. size(pp_a_sp) < nbpp_pair) then
        cap = size(pp_i)
        if (allocated(pp_a_sp)) deallocate(pp_a_sp, pp_b_sp, pp_q_sp)
        allocate(pp_a_sp(cap), pp_b_sp(cap), pp_q_sp(cap))
      end if
    end if

    if (rule == VDW_ARITHMETIC) then
      do ip = 1, nbpp_pair
        i    = nbpp(ip)%i
        j    = nbpp(ip)%j
        ilj  = nbpp(ip)%LJcod
        iaci = iac(i)
        iacj = iac(j)
        pp_i(ip) = i
        pp_j(ip) = j
        a6  = iaclib(iaci)%avdw(ilj) + iaclib(iacj)%avdw(ilj)
        a6  = a6 * a6
        a6  = a6 * a6 * a6
        bij = iaclib(iaci)%bvdw(ilj) * iaclib(iacj)%bvdw(ilj)
        pp_a(ip) = bij * a6 * a6
        pp_b(ip) = 2.0_dp * bij * a6
        ! Match legacy FP32 charge product promoted to FP64 before scaling
        qij = real(crg(i) * crg(j), dp)
        if (ilj == 3) qij = qij * el14_scale
        pp_q(ip) = qij
      end do
    else
      do ip = 1, nbpp_pair
        i    = nbpp(ip)%i
        j    = nbpp(ip)%j
        ilj  = nbpp(ip)%LJcod
        iaci = iac(i)
        iacj = iac(j)
        pp_i(ip) = i
        pp_j(ip) = j
        pp_a(ip) = iaclib(iaci)%avdw(ilj) * iaclib(iacj)%avdw(ilj)
        pp_b(ip) = iaclib(iaci)%bvdw(ilj) * iaclib(iacj)%bvdw(ilj)
        ! Match legacy FP32 charge product promoted to FP64 before scaling
        qij = real(crg(i) * crg(j), dp)
        if (ilj == 3) qij = qij * el14_scale
        pp_q(ip) = qij
      end do
    end if

    if (mixed_prec) then
      do ip = 1, nbpp_pair
        pp_a_sp(ip) = real(pp_a(ip), sp)
        pp_b_sp(ip) = real(pp_b(ip), sp)
        pp_q_sp(ip) = real(pp_q(ip), sp)
      end do
    end if
  end subroutine nb_fast_build_pp

  ! ---------------------------------------------------------------------------
  ! Populate flat precomputed SoA buffer for solute-solvent pairs
  ! ---------------------------------------------------------------------------
  subroutine nb_fast_build_pw(nbpw, nbpw_pair, iac, iaclib, crg, mixed_prec, vdw_rule)
    type(nb_type), intent(in)   :: nbpw(:)
    integer, intent(in)         :: nbpw_pair
    integer(tiny), intent(in)   :: iac(:)
    type(iac_type), intent(in)  :: iaclib(:)
    real(dp), intent(in)        :: crg(:)
    logical, intent(in)         :: mixed_prec
    integer, intent(in), optional :: vdw_rule

    integer :: ip, i, j, iaci, iacj, ilj, cap, rule
    real(dp) :: a6, bij

    rule = VDW_GEOMETRIC
    if (present(vdw_rule)) rule = vdw_rule

    n_pw_fast = nbpw_pair
    if (nbpw_pair <= 0) return

    if (.not. allocated(pw_i) .or. size(pw_i) < nbpw_pair) then
      cap = max(nbpw_pair, nbpw_pair + nbpw_pair / 4 + 64)
      if (allocated(pw_i)) deallocate(pw_i, pw_j, pw_a, pw_b, pw_q)
      allocate(pw_i(cap), pw_j(cap), pw_a(cap), pw_b(cap), pw_q(cap))
    end if

    if (mixed_prec) then
      if (.not. allocated(pw_a_sp) .or. size(pw_a_sp) < nbpw_pair) then
        cap = size(pw_i)
        if (allocated(pw_a_sp)) deallocate(pw_a_sp, pw_b_sp, pw_q_sp)
        allocate(pw_a_sp(cap), pw_b_sp(cap), pw_q_sp(cap))
      end if
    end if

    if (rule == VDW_ARITHMETIC) then
      do ip = 1, nbpw_pair
        i    = nbpw(ip)%i
        j    = nbpw(ip)%j
        ilj  = nbpw(ip)%LJcod
        iaci = iac(i)
        iacj = iac(j)
        pw_i(ip) = i
        pw_j(ip) = j
        a6  = iaclib(iaci)%avdw(ilj) + iaclib(iacj)%avdw(ilj)
        a6  = a6 * a6
        a6  = a6 * a6 * a6
        bij = iaclib(iaci)%bvdw(ilj) * iaclib(iacj)%bvdw(ilj)
        pw_a(ip) = bij * a6 * a6
        pw_b(ip) = 2.0_dp * bij * a6
        pw_q(ip) = real(crg(i) * crg(j), dp)
      end do
    else
      do ip = 1, nbpw_pair
        i    = nbpw(ip)%i
        j    = nbpw(ip)%j
        ilj  = nbpw(ip)%LJcod
        iaci = iac(i)
        iacj = iac(j)
        pw_i(ip) = i
        pw_j(ip) = j
        pw_a(ip) = iaclib(iaci)%avdw(ilj) * iaclib(iacj)%avdw(ilj)
        pw_b(ip) = iaclib(iaci)%bvdw(ilj) * iaclib(iacj)%bvdw(ilj)
        pw_q(ip) = real(crg(i) * crg(j), dp)
      end do
    end if

    if (mixed_prec) then
      do ip = 1, nbpw_pair
        pw_a_sp(ip) = real(pw_a(ip), sp)
        pw_b_sp(ip) = real(pw_b(ip), sp)
        pw_q_sp(ip) = real(pw_q(ip), sp)
      end do
    end if
  end subroutine nb_fast_build_pw

  ! ---------------------------------------------------------------------------
  ! Populate flat CSR buffer for SPC water-water pairs from sentinel nbww(:)
  ! ---------------------------------------------------------------------------
  subroutine nb_fast_build_ww(nbww, nbww_pair, iw_start, iw_end, nat_solute, &
                              iac, iaclib, ljcod, crg_ow, crg_hw, vdw_rule)
    integer(ai), intent(in)     :: nbww(:)
    integer, intent(in)         :: nbww_pair, iw_start, iw_end, nat_solute
    integer(tiny), intent(in)   :: iac(:)
    type(iac_type), intent(in)  :: iaclib(:)
    integer, intent(in)         :: ljcod(:,:)
    real(dp), intent(in)        :: crg_ow, crg_hw
    integer, intent(in), optional :: vdw_rule

    integer :: nmols, m, ip, k, cap, iac_ow, ilj, rule
    real(dp) :: a6, bij

    rule = VDW_GEOMETRIC
    if (present(vdw_rule)) rule = vdw_rule

    ww_iw_start = iw_start
    ww_iw_end   = iw_end
    nmols = iw_end - iw_start + 1
    if (nmols <= 0 .or. nbww_pair <= 0) then
      n_ww_mols  = 0
      n_ww_pairs = 0
      return
    end if

    n_ww_mols = nmols
    if (.not. allocated(ww_start) .or. size(ww_start) < nmols) then
      if (allocated(ww_start)) deallocate(ww_start, ww_end)
      allocate(ww_start(nmols), ww_end(nmols))
    end if

    if (.not. allocated(ww_j) .or. size(ww_j) < nbww_pair) then
      cap = max(nbww_pair, nbww_pair + nbww_pair / 4 + 64)
      if (allocated(ww_j)) deallocate(ww_j)
      allocate(ww_j(cap))
    end if

    ! Precompute SPC water-water interaction constants in FP64 & FP32
    iac_ow = iac(nat_solute + 1)
    ilj    = ljcod(iac_ow, iac_ow)
    if (rule == VDW_ARITHMETIC) then
      a6  = iaclib(iac_ow)%avdw(ilj) + iaclib(iac_ow)%avdw(ilj)
      a6  = a6 * a6
      a6  = a6 * a6 * a6
      bij = iaclib(iac_ow)%bvdw(ilj) * iaclib(iac_ow)%bvdw(ilj)
      ww_A_OO = bij * a6 * a6
      ww_B_OO = 2.0_dp * bij * a6
    else
      ww_A_OO = iaclib(iac_ow)%avdw(ilj) * iaclib(iac_ow)%avdw(ilj)
      ww_B_OO = iaclib(iac_ow)%bvdw(ilj) * iaclib(iac_ow)%bvdw(ilj)
    end if
    ww_qOO  = real(crg_ow * crg_ow, dp)
    ww_qOH  = real(crg_ow * crg_hw, dp)
    ww_qHH  = real(crg_hw * crg_hw, dp)

    ww_A_OO_sp = real(ww_A_OO, sp)
    ww_B_OO_sp = real(ww_B_OO, sp)
    ww_qOO_sp  = real(ww_qOO, sp)
    ww_qOH_sp  = real(ww_qOH, sp)
    ww_qHH_sp  = real(ww_qHH, sp)

    ip = 1
    k  = 0
    do m = 1, nmols
      ww_start(m) = k + 1
      do while (nbww(ip) /= 0)
        k = k + 1
        ww_j(k) = nbww(ip)
        ip = ip + 1
      end do
      ww_end(m) = k
      ip = ip + 1 ! skip 0 sentinel
    end do
    n_ww_pairs = k
  end subroutine nb_fast_build_ww

  ! ---------------------------------------------------------------------------
  ! Populate compact active-atom list for LRF Taylor expansion
  ! ---------------------------------------------------------------------------
  subroutine nb_fast_build_lrf(natom, use_PBC, excl, iqatom, iwhich_cgp, crg, atom_active)
    integer, intent(in)         :: natom
    logical, intent(in)         :: use_PBC
    logical, intent(in)         :: excl(:)
    integer(tiny), intent(in)   :: iqatom(:)
    integer(ai), intent(in)     :: iwhich_cgp(:)
    real(dp), intent(in)        :: crg(:)
    logical, intent(in), optional :: atom_active(:)

    integer :: i, k
    logical :: is_act

    if (natom <= 0) then
      n_lrf_atoms = 0
      return
    end if

    if (.not. allocated(lrf_atoms) .or. size(lrf_atoms) < natom) then
      if (allocated(lrf_atoms)) deallocate(lrf_atoms, lrf_ic, lrf_q)
      allocate(lrf_atoms(natom), lrf_ic(natom), lrf_q(natom))
    end if

    k = 0
    if (use_PBC) then
      do i = 1, natom
        is_act = .true.
        if (present(atom_active)) is_act = atom_active(i)
        if (is_act .and. iqatom(i) == 0) then
          k = k + 1
          lrf_atoms(k) = i
          lrf_ic(k)    = iwhich_cgp(i)
          lrf_q(k)     = real(crg(i), dp)
        end if
      end do
    else
      do i = 1, natom
        is_act = .true.
        if (present(atom_active)) is_act = atom_active(i)
        if (is_act .and. (.not. excl(i)) .and. (iqatom(i) == 0)) then
          k = k + 1
          lrf_atoms(k) = i
          lrf_ic(k)    = iwhich_cgp(i)
          lrf_q(k)     = real(crg(i), dp)
        end if
      end do
    end if
    n_lrf_atoms = k
  end subroutine nb_fast_build_lrf

  ! ---------------------------------------------------------------------------
  ! Shared chunked pair-list kernel (double precision)
  ! Compute loop has zero scalar FP reductions so it auto-vectorizes under -O3
  ! without requiring -ffast-math.
  ! ---------------------------------------------------------------------------
  subroutine nonbond_pair_chunk_dp(npairs, pi, pj, pa, pb, pq, x, d, nat3, &
                                   e_el, e_vdw, calc_energy, pair_mask, use_mask)
    integer, intent(in)     :: npairs, nat3
    integer, intent(in)     :: pi(:), pj(:)
    real(dp), intent(in)    :: pa(:), pb(:), pq(:)
    real(dp), intent(in)    :: x(:)
    real(dp), intent(inout) :: d(:)
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, use_mask
    real(dp), intent(in)    :: pair_mask(:)

    integer :: base, nlen, k, i3, j3
    integer :: i3_c(NB_CHUNK), j3_c(NB_CHUNK)
    real(dp) :: dx1(NB_CHUNK), dx2(NB_CHUNK), dx3(NB_CHUNK)
    real(dp) :: fx(NB_CHUNK), fy(NB_CHUNK), fz(NB_CHUNK)
    real(dp) :: vel_c(NB_CHUNK), vvdw_c(NB_CHUNK)
    real(dp) :: msk, inv_r2, inv_r, inv_r6, vel, va, vb, dv
    real(dp) :: eel_acc, evdw_acc
#ifdef _OPENMP
    integer :: tid, nthreads, idx_d, t
#endif

    if (npairs <= 0) return

    eel_acc   = 0.0_dp
    evdw_acc  = 0.0_dp

#ifdef _OPENMP
    nthreads = omp_get_max_threads()
    if (nthreads > 1 .and. npairs >= 4 * NB_CHUNK) then
      call ensure_omp_buffer(nat3, nthreads)
      !$omp parallel default(none) &
      !$omp shared(npairs, nat3, pi, pj, pa, pb, pq, x, d, d_omp, calc_energy, nthreads, &
      !$omp        pair_mask, use_mask) &
      !$omp private(base, nlen, k, i3, j3, i3_c, j3_c, dx1, dx2, dx3, fx, fy, fz, &
      !$omp         vel_c, vvdw_c, msk, inv_r2, inv_r, inv_r6, vel, va, vb, dv, &
      !$omp         tid, idx_d, t) &
      !$omp reduction(+:eel_acc, evdw_acc)
      tid = omp_get_thread_num() + 1
      d_omp(1:nat3, tid) = 0.0_dp

      if (calc_energy) then
        !$omp do schedule(static)
        do base = 0, npairs - 1, NB_CHUNK
          nlen = min(NB_CHUNK, npairs - base)
          do k = 1, nlen
            i3 = pi(base + k) * 3 - 3
            j3 = pj(base + k) * 3 - 3
            i3_c(k) = i3
            j3_c(k) = j3
            dx1(k) = x(j3 + 1) - x(i3 + 1)
            dx2(k) = x(j3 + 2) - x(i3 + 2)
            dx3(k) = x(j3 + 3) - x(i3 + 3)
          end do

          !$omp simd
          do k = 1, nlen
            inv_r2    = 1.0_dp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
            inv_r     = sqrt(inv_r2)
            inv_r6    = inv_r2 * inv_r2 * inv_r2
            vel       = pq(base + k) * inv_r
            va        = pa(base + k) * (inv_r6 * inv_r6)
            vb        = pb(base + k) * inv_r6
            dv        = inv_r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
            if (use_mask) then
              msk = pair_mask(base + k)
              fx(k)     = (dv * dx1(k)) * msk
              fy(k)     = (dv * dx2(k)) * msk
              fz(k)     = (dv * dx3(k)) * msk
              vel_c(k)  = vel * msk
              vvdw_c(k) = (va - vb) * msk
            else
              fx(k)     = dv * dx1(k)
              fy(k)     = dv * dx2(k)
              fz(k)     = dv * dx3(k)
              vel_c(k)  = vel
              vvdw_c(k) = va - vb
            end if
          end do

          do k = 1, nlen
            i3 = i3_c(k)
            j3 = j3_c(k)
            d_omp(i3 + 1, tid) = d_omp(i3 + 1, tid) - fx(k)
            d_omp(i3 + 2, tid) = d_omp(i3 + 2, tid) - fy(k)
            d_omp(i3 + 3, tid) = d_omp(i3 + 3, tid) - fz(k)
            d_omp(j3 + 1, tid) = d_omp(j3 + 1, tid) + fx(k)
            d_omp(j3 + 2, tid) = d_omp(j3 + 2, tid) + fy(k)
            d_omp(j3 + 3, tid) = d_omp(j3 + 3, tid) + fz(k)
            eel_acc  = eel_acc  + vel_c(k)
            evdw_acc = evdw_acc + vvdw_c(k)
          end do
        end do
        !$omp end do
      else
        !$omp do schedule(static)
        do base = 0, npairs - 1, NB_CHUNK
          nlen = min(NB_CHUNK, npairs - base)
          do k = 1, nlen
            i3 = pi(base + k) * 3 - 3
            j3 = pj(base + k) * 3 - 3
            i3_c(k) = i3
            j3_c(k) = j3
            dx1(k) = x(j3 + 1) - x(i3 + 1)
            dx2(k) = x(j3 + 2) - x(i3 + 2)
            dx3(k) = x(j3 + 3) - x(i3 + 3)
          end do

          !$omp simd
          do k = 1, nlen
            inv_r2 = 1.0_dp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
            inv_r  = sqrt(inv_r2)
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            vel    = pq(base + k) * inv_r
            va     = pa(base + k) * (inv_r6 * inv_r6)
            vb     = pb(base + k) * inv_r6
            dv     = inv_r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
            if (use_mask) then
              msk = pair_mask(base + k)
              fx(k) = (dv * dx1(k)) * msk
              fy(k) = (dv * dx2(k)) * msk
              fz(k) = (dv * dx3(k)) * msk
            else
              fx(k) = dv * dx1(k)
              fy(k) = dv * dx2(k)
              fz(k) = dv * dx3(k)
            end if
          end do

          do k = 1, nlen
            i3 = i3_c(k)
            j3 = j3_c(k)
            d_omp(i3 + 1, tid) = d_omp(i3 + 1, tid) - fx(k)
            d_omp(i3 + 2, tid) = d_omp(i3 + 2, tid) - fy(k)
            d_omp(i3 + 3, tid) = d_omp(i3 + 3, tid) - fz(k)
            d_omp(j3 + 1, tid) = d_omp(j3 + 1, tid) + fx(k)
            d_omp(j3 + 2, tid) = d_omp(j3 + 2, tid) + fy(k)
            d_omp(j3 + 3, tid) = d_omp(j3 + 3, tid) + fz(k)
          end do
        end do
        !$omp end do
      end if

      !$omp do schedule(static)
      do idx_d = 1, nat3
        do t = 1, nthreads
          d(idx_d) = d(idx_d) + d_omp(idx_d, t)
        end do
      end do
      !$omp end do
      !$omp end parallel

      if (calc_energy) then
        e_el  = e_el  + eel_acc
        e_vdw = e_vdw + evdw_acc
      end if
      return
    end if
#endif

    if (calc_energy) then
      do base = 0, npairs - 1, NB_CHUNK
        nlen = min(NB_CHUNK, npairs - base)
        do k = 1, nlen
          i3 = pi(base + k) * 3 - 3
          j3 = pj(base + k) * 3 - 3
          i3_c(k) = i3
          j3_c(k) = j3
          dx1(k) = x(j3 + 1) - x(i3 + 1)
          dx2(k) = x(j3 + 2) - x(i3 + 2)
          dx3(k) = x(j3 + 3) - x(i3 + 3)
        end do

        !$omp simd
        do k = 1, nlen
          inv_r2    = 1.0_dp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
          inv_r     = sqrt(inv_r2)
          inv_r6    = inv_r2 * inv_r2 * inv_r2
          vel       = pq(base + k) * inv_r
          va        = pa(base + k) * (inv_r6 * inv_r6)
          vb        = pb(base + k) * inv_r6
          dv        = inv_r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
          if (use_mask) then
            msk = pair_mask(base + k)
            fx(k)     = (dv * dx1(k)) * msk
            fy(k)     = (dv * dx2(k)) * msk
            fz(k)     = (dv * dx3(k)) * msk
            vel_c(k)  = vel * msk
            vvdw_c(k) = (va - vb) * msk
          else
            fx(k)     = dv * dx1(k)
            fy(k)     = dv * dx2(k)
            fz(k)     = dv * dx3(k)
            vel_c(k)  = vel
            vvdw_c(k) = va - vb
          end if
        end do

        do k = 1, nlen
          i3 = i3_c(k)
          j3 = j3_c(k)
          d(i3 + 1) = d(i3 + 1) - fx(k)
          d(i3 + 2) = d(i3 + 2) - fy(k)
          d(i3 + 3) = d(i3 + 3) - fz(k)
          d(j3 + 1) = d(j3 + 1) + fx(k)
          d(j3 + 2) = d(j3 + 2) + fy(k)
          d(j3 + 3) = d(j3 + 3) + fz(k)
          eel_acc  = eel_acc  + vel_c(k)
          evdw_acc = evdw_acc + vvdw_c(k)
        end do
      end do
      e_el  = e_el  + eel_acc
      e_vdw = e_vdw + evdw_acc
    else
      do base = 0, npairs - 1, NB_CHUNK
        nlen = min(NB_CHUNK, npairs - base)
        do k = 1, nlen
          i3 = pi(base + k) * 3 - 3
          j3 = pj(base + k) * 3 - 3
          i3_c(k) = i3
          j3_c(k) = j3
          dx1(k) = x(j3 + 1) - x(i3 + 1)
          dx2(k) = x(j3 + 2) - x(i3 + 2)
          dx3(k) = x(j3 + 3) - x(i3 + 3)
        end do

        !$omp simd
        do k = 1, nlen
          inv_r2 = 1.0_dp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
          inv_r  = sqrt(inv_r2)
          inv_r6 = inv_r2 * inv_r2 * inv_r2
          vel    = pq(base + k) * inv_r
          va     = pa(base + k) * (inv_r6 * inv_r6)
          vb     = pb(base + k) * inv_r6
          dv     = inv_r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
          if (use_mask) then
            msk = pair_mask(base + k)
            fx(k) = (dv * dx1(k)) * msk
            fy(k) = (dv * dx2(k)) * msk
            fz(k) = (dv * dx3(k)) * msk
          else
            fx(k) = dv * dx1(k)
            fy(k) = dv * dx2(k)
            fz(k) = dv * dx3(k)
          end if
        end do

        do k = 1, nlen
          i3 = i3_c(k)
          j3 = j3_c(k)
          d(i3 + 1) = d(i3 + 1) - fx(k)
          d(i3 + 2) = d(i3 + 2) - fy(k)
          d(i3 + 3) = d(i3 + 3) - fz(k)
          d(j3 + 1) = d(j3 + 1) + fx(k)
          d(j3 + 2) = d(j3 + 2) + fy(k)
          d(j3 + 3) = d(j3 + 3) + fz(k)
        end do
      end do
    end if
  end subroutine nonbond_pair_chunk_dp

  ! ---------------------------------------------------------------------------
  ! Shared chunked pair-list kernel (mixed precision: FP32 compute, FP64 accum)
  ! ---------------------------------------------------------------------------
  subroutine nonbond_pair_chunk_sp(npairs, pi, pj, pa_sp, pb_sp, pq_sp, x, d, nat3, &
                                   e_el, e_vdw, calc_energy, pair_mask, use_mask)
    integer, intent(in)     :: npairs, nat3
    integer, intent(in)     :: pi(:), pj(:)
    real(sp), intent(in)    :: pa_sp(:), pb_sp(:), pq_sp(:)
    real(dp), intent(in)    :: x(:)
    real(dp), intent(inout) :: d(:)
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, use_mask
    real(dp), intent(in)    :: pair_mask(:)

    integer :: base, nlen, k, i3, j3
    integer :: i3_c(NB_CHUNK), j3_c(NB_CHUNK)
    real(sp) :: dx1(NB_CHUNK), dx2(NB_CHUNK), dx3(NB_CHUNK)
    real(sp) :: fx(NB_CHUNK), fy(NB_CHUNK), fz(NB_CHUNK)
    real(sp) :: vel_c(NB_CHUNK), vvdw_c(NB_CHUNK)
    real(sp) :: msk, inv_r2, inv_r, inv_r6, vel, va, vb, dv
    real(dp) :: fx_d, fy_d, fz_d
    real(dp) :: eel_acc, evdw_acc
#ifdef _OPENMP
    integer :: tid, nthreads, idx_d, t
#endif

    if (npairs <= 0) return

    eel_acc   = 0.0_dp
    evdw_acc  = 0.0_dp

#ifdef _OPENMP
    nthreads = omp_get_max_threads()
    if (nthreads > 1 .and. npairs >= 4 * NB_CHUNK) then
      call ensure_omp_buffer(nat3, nthreads)
      !$omp parallel default(none) &
      !$omp shared(npairs, nat3, pi, pj, pa_sp, pb_sp, pq_sp, x, d, d_omp, calc_energy, nthreads, &
      !$omp        pair_mask, use_mask) &
      !$omp private(base, nlen, k, i3, j3, i3_c, j3_c, dx1, dx2, dx3, fx, fy, fz, &
      !$omp         vel_c, vvdw_c, msk, inv_r2, inv_r, inv_r6, vel, va, vb, dv, &
      !$omp         fx_d, fy_d, fz_d, tid, idx_d, t) &
      !$omp reduction(+:eel_acc, evdw_acc)
      tid = omp_get_thread_num() + 1
      d_omp(1:nat3, tid) = 0.0_dp

      if (calc_energy) then
        !$omp do schedule(static)
        do base = 0, npairs - 1, NB_CHUNK
          nlen = min(NB_CHUNK, npairs - base)
          do k = 1, nlen
            i3 = pi(base + k) * 3 - 3
            j3 = pj(base + k) * 3 - 3
            i3_c(k) = i3
            j3_c(k) = j3
            dx1(k) = real(x(j3 + 1) - x(i3 + 1), sp)
            dx2(k) = real(x(j3 + 2) - x(i3 + 2), sp)
            dx3(k) = real(x(j3 + 3) - x(i3 + 3), sp)
          end do

          !$omp simd
          do k = 1, nlen
            inv_r2    = 1.0_sp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
            inv_r     = sqrt(inv_r2)
            inv_r6    = inv_r2 * inv_r2 * inv_r2
            vel       = pq_sp(base + k) * inv_r
            va        = pa_sp(base + k) * (inv_r6 * inv_r6)
            vb        = pb_sp(base + k) * inv_r6
            dv        = inv_r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
            if (use_mask) then
              msk = real(pair_mask(base + k), sp)
              fx(k)     = (dv * dx1(k)) * msk
              fy(k)     = (dv * dx2(k)) * msk
              fz(k)     = (dv * dx3(k)) * msk
              vel_c(k)  = vel * msk
              vvdw_c(k) = (va - vb) * msk
            else
              fx(k)     = dv * dx1(k)
              fy(k)     = dv * dx2(k)
              fz(k)     = dv * dx3(k)
              vel_c(k)  = vel
              vvdw_c(k) = va - vb
            end if
          end do

          do k = 1, nlen
            i3 = i3_c(k)
            j3 = j3_c(k)
            fx_d = real(fx(k), dp)
            fy_d = real(fy(k), dp)
            fz_d = real(fz(k), dp)
            d_omp(i3 + 1, tid) = d_omp(i3 + 1, tid) - fx_d
            d_omp(i3 + 2, tid) = d_omp(i3 + 2, tid) - fy_d
            d_omp(i3 + 3, tid) = d_omp(i3 + 3, tid) - fz_d
            d_omp(j3 + 1, tid) = d_omp(j3 + 1, tid) + fx_d
            d_omp(j3 + 2, tid) = d_omp(j3 + 2, tid) + fy_d
            d_omp(j3 + 3, tid) = d_omp(j3 + 3, tid) + fz_d
            eel_acc  = eel_acc  + real(vel_c(k), dp)
            evdw_acc = evdw_acc + real(vvdw_c(k), dp)
          end do
        end do
        !$omp end do
      else
        !$omp do schedule(static)
        do base = 0, npairs - 1, NB_CHUNK
          nlen = min(NB_CHUNK, npairs - base)
          do k = 1, nlen
            i3 = pi(base + k) * 3 - 3
            j3 = pj(base + k) * 3 - 3
            i3_c(k) = i3
            j3_c(k) = j3
            dx1(k) = real(x(j3 + 1) - x(i3 + 1), sp)
            dx2(k) = real(x(j3 + 2) - x(i3 + 2), sp)
            dx3(k) = real(x(j3 + 3) - x(i3 + 3), sp)
          end do

          !$omp simd
          do k = 1, nlen
            inv_r2 = 1.0_sp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
            inv_r  = sqrt(inv_r2)
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            vel    = pq_sp(base + k) * inv_r
            va     = pa_sp(base + k) * (inv_r6 * inv_r6)
            vb     = pb_sp(base + k) * inv_r6
            dv     = inv_r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
            if (use_mask) then
              msk = real(pair_mask(base + k), sp)
              fx(k) = (dv * dx1(k)) * msk
              fy(k) = (dv * dx2(k)) * msk
              fz(k) = (dv * dx3(k)) * msk
            else
              fx(k) = dv * dx1(k)
              fy(k) = dv * dx2(k)
              fz(k) = dv * dx3(k)
            end if
          end do

          do k = 1, nlen
            i3 = i3_c(k)
            j3 = j3_c(k)
            fx_d = real(fx(k), dp)
            fy_d = real(fy(k), dp)
            fz_d = real(fz(k), dp)
            d_omp(i3 + 1, tid) = d_omp(i3 + 1, tid) - fx_d
            d_omp(i3 + 2, tid) = d_omp(i3 + 2, tid) - fy_d
            d_omp(i3 + 3, tid) = d_omp(i3 + 3, tid) - fz_d
            d_omp(j3 + 1, tid) = d_omp(j3 + 1, tid) + fx_d
            d_omp(j3 + 2, tid) = d_omp(j3 + 2, tid) + fy_d
            d_omp(j3 + 3, tid) = d_omp(j3 + 3, tid) + fz_d
          end do
        end do
        !$omp end do
      end if

      !$omp do schedule(static)
      do idx_d = 1, nat3
        do t = 1, nthreads
          d(idx_d) = d(idx_d) + d_omp(idx_d, t)
        end do
      end do
      !$omp end do
      !$omp end parallel

      if (calc_energy) then
        e_el  = e_el  + eel_acc
        e_vdw = e_vdw + evdw_acc
      end if
      return
    end if
#endif

    if (calc_energy) then
      do base = 0, npairs - 1, NB_CHUNK
        nlen = min(NB_CHUNK, npairs - base)
        do k = 1, nlen
          i3 = pi(base + k) * 3 - 3
          j3 = pj(base + k) * 3 - 3
          i3_c(k) = i3
          j3_c(k) = j3
          dx1(k) = real(x(j3 + 1) - x(i3 + 1), sp)
          dx2(k) = real(x(j3 + 2) - x(i3 + 2), sp)
          dx3(k) = real(x(j3 + 3) - x(i3 + 3), sp)
        end do

        !$omp simd
        do k = 1, nlen
          inv_r2    = 1.0_sp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
          inv_r     = sqrt(inv_r2)
          inv_r6    = inv_r2 * inv_r2 * inv_r2
          vel       = pq_sp(base + k) * inv_r
          va        = pa_sp(base + k) * (inv_r6 * inv_r6)
          vb        = pb_sp(base + k) * inv_r6
          dv        = inv_r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
          if (use_mask) then
            msk = real(pair_mask(base + k), sp)
            fx(k)     = (dv * dx1(k)) * msk
            fy(k)     = (dv * dx2(k)) * msk
            fz(k)     = (dv * dx3(k)) * msk
            vel_c(k)  = vel * msk
            vvdw_c(k) = (va - vb) * msk
          else
            fx(k)     = dv * dx1(k)
            fy(k)     = dv * dx2(k)
            fz(k)     = dv * dx3(k)
            vel_c(k)  = vel
            vvdw_c(k) = va - vb
          end if
        end do

        do k = 1, nlen
          i3 = i3_c(k)
          j3 = j3_c(k)
          fx_d = real(fx(k), dp)
          fy_d = real(fy(k), dp)
          fz_d = real(fz(k), dp)
          d(i3 + 1) = d(i3 + 1) - fx_d
          d(i3 + 2) = d(i3 + 2) - fy_d
          d(i3 + 3) = d(i3 + 3) - fz_d
          d(j3 + 1) = d(j3 + 1) + fx_d
          d(j3 + 2) = d(j3 + 2) + fy_d
          d(j3 + 3) = d(j3 + 3) + fz_d
          eel_acc  = eel_acc  + real(vel_c(k), dp)
          evdw_acc = evdw_acc + real(vvdw_c(k), dp)
        end do
      end do
      e_el  = e_el  + eel_acc
      e_vdw = e_vdw + evdw_acc
    else
      do base = 0, npairs - 1, NB_CHUNK
        nlen = min(NB_CHUNK, npairs - base)
        do k = 1, nlen
          i3 = pi(base + k) * 3 - 3
          j3 = pj(base + k) * 3 - 3
          i3_c(k) = i3
          j3_c(k) = j3
          dx1(k) = real(x(j3 + 1) - x(i3 + 1), sp)
          dx2(k) = real(x(j3 + 2) - x(i3 + 2), sp)
          dx3(k) = real(x(j3 + 3) - x(i3 + 3), sp)
        end do

        !$omp simd
        do k = 1, nlen
          inv_r2 = 1.0_sp / (dx1(k)*dx1(k) + dx2(k)*dx2(k) + dx3(k)*dx3(k))
          inv_r  = sqrt(inv_r2)
          inv_r6 = inv_r2 * inv_r2 * inv_r2
          vel    = pq_sp(base + k) * inv_r
          va     = pa_sp(base + k) * (inv_r6 * inv_r6)
          vb     = pb_sp(base + k) * inv_r6
          dv     = inv_r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
          if (use_mask) then
            msk = real(pair_mask(base + k), sp)
            fx(k) = (dv * dx1(k)) * msk
            fy(k) = (dv * dx2(k)) * msk
            fz(k) = (dv * dx3(k)) * msk
          else
            fx(k) = dv * dx1(k)
            fy(k) = dv * dx2(k)
            fz(k) = dv * dx3(k)
          end if
        end do

        do k = 1, nlen
          i3 = i3_c(k)
          j3 = j3_c(k)
          fx_d = real(fx(k), dp)
          fy_d = real(fy(k), dp)
          fz_d = real(fz(k), dp)
          d(i3 + 1) = d(i3 + 1) - fx_d
          d(i3 + 2) = d(i3 + 2) - fy_d
          d(i3 + 3) = d(i3 + 3) - fz_d
          d(j3 + 1) = d(j3 + 1) + fx_d
          d(j3 + 2) = d(j3 + 2) + fy_d
          d(j3 + 3) = d(j3 + 3) + fz_d
        end do
      end do
    end if
  end subroutine nonbond_pair_chunk_sp

  ! ---------------------------------------------------------------------------
  ! Public PP kernel dispatcher
  ! ---------------------------------------------------------------------------
  subroutine nonbond_pp_fast(x, d, nat3, e_el, e_vdw, calc_energy, mixed_prec, pair_mask, use_mask)
    real(dp), intent(in)    :: x(:), pair_mask(:)
    real(dp), intent(inout) :: d(:)
    integer, intent(in)     :: nat3
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, mixed_prec, use_mask

    if (n_pp_fast <= 0) return
    if (mixed_prec) then
      call nonbond_pair_chunk_sp(n_pp_fast, pp_i, pp_j, pp_a_sp, pp_b_sp, pp_q_sp, &
                                 x, d, nat3, e_el, e_vdw, calc_energy, pair_mask, use_mask)
    else
      call nonbond_pair_chunk_dp(n_pp_fast, pp_i, pp_j, pp_a, pp_b, pp_q, &
                                 x, d, nat3, e_el, e_vdw, calc_energy, pair_mask, use_mask)
    end if
  end subroutine nonbond_pp_fast

  ! ---------------------------------------------------------------------------
  ! Public PW kernel dispatcher
  ! ---------------------------------------------------------------------------
  subroutine nonbond_pw_fast(x, d, nat3, e_el, e_vdw, calc_energy, mixed_prec, pair_mask, use_mask)
    real(dp), intent(in)    :: x(:), pair_mask(:)
    real(dp), intent(inout) :: d(:)
    integer, intent(in)     :: nat3
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, mixed_prec, use_mask

    if (n_pw_fast <= 0) return
    if (mixed_prec) then
      call nonbond_pair_chunk_sp(n_pw_fast, pw_i, pw_j, pw_a_sp, pw_b_sp, pw_q_sp, &
                                 x, d, nat3, e_el, e_vdw, calc_energy, pair_mask, use_mask)
    else
      call nonbond_pair_chunk_dp(n_pw_fast, pw_i, pw_j, pw_a, pw_b, pw_q, &
                                 x, d, nat3, e_el, e_vdw, calc_energy, pair_mask, use_mask)
    end if
  end subroutine nonbond_pw_fast

  ! ---------------------------------------------------------------------------
  ! SPC water-water chunked SIMD kernel (double precision)
  ! Zero scalar FP reductions in the SIMD compute loop so GCC vectorizes it
  ! cleanly without requiring -ffast-math.
  ! ---------------------------------------------------------------------------
  subroutine nonbond_ww_spc_fast_dp(x, d, nat3, nat_solute, e_el, e_vdw, calc_energy, &
                                    rcut, use_rcut)
    real(dp), intent(in)    :: x(:)
    real(dp), intent(inout) :: d(:)
    integer, intent(in)     :: nat3, nat_solute
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, use_rcut
    real(dp), intent(in)    :: rcut

    integer :: m, iw, iO, i_start, i_end, base, nlen, k, jO
    integer :: jO_c(NB_CHUNK)
    real(dp) :: xiO, yiO, ziO, xiH1, yiH1, ziH1, xiH2, yiH2, ziH2
    real(dp) :: fiOx, fiOy, fiOz, fiH1x, fiH1y, fiH1z, fiH2x, fiH2y, fiH2z
    real(dp) :: xjO(NB_CHUNK), yjO(NB_CHUNK), zjO(NB_CHUNK)
    real(dp) :: xjH1(NB_CHUNK), yjH1(NB_CHUNK), zjH1(NB_CHUNK)
    real(dp) :: xjH2(NB_CHUNK), yjH2(NB_CHUNK), zjH2(NB_CHUNK)
    real(dp) :: fjOx(NB_CHUNK), fjOy(NB_CHUNK), fjOz(NB_CHUNK)
    real(dp) :: fjH1x(NB_CHUNK), fjH1y(NB_CHUNK), fjH1z(NB_CHUNK)
    real(dp) :: fjH2x(NB_CHUNK), fjH2y(NB_CHUNK), fjH2z(NB_CHUNK)
    real(dp) :: ciOx(NB_CHUNK), ciOy(NB_CHUNK), ciOz(NB_CHUNK)
    real(dp) :: ciH1x(NB_CHUNK), ciH1y(NB_CHUNK), ciH1z(NB_CHUNK)
    real(dp) :: ciH2x(NB_CHUNK), ciH2y(NB_CHUNK), ciH2z(NB_CHUNK)
    real(dp) :: eel_c(NB_CHUNK), evdw_c(NB_CHUNK)
    real(dp) :: dx, dy, dz, d2_oo, rcut2_eff, msk, r2, inv_r, r6, vel, va, vb, dv
    real(dp) :: fx, fy, fz
    real(dp) :: sOx, sOy, sOz, sH1x, sH1y, sH1z, sH2x, sH2y, sH2z
    real(dp) :: fOx, fOy, fOz, fH1x, fH1y, fH1z, fH2x, fH2y, fH2z, etot
    real(dp) :: aOO, bOO, qOO, qOH, qHH
    real(dp) :: eel_acc, evdw_acc
#ifdef _OPENMP
    integer :: tid, nthreads, idx_d, t
#endif

    if (n_ww_mols <= 0 .or. n_ww_pairs <= 0) return

    aOO = ww_A_OO
    bOO = ww_B_OO
    qOO = ww_qOO
    qOH = ww_qOH
    qHH = ww_qHH
    eel_acc   = 0.0_dp
    evdw_acc  = 0.0_dp
    rcut2_eff = rcut * rcut

#ifdef _OPENMP
    nthreads = omp_get_max_threads()
    if (nthreads > 1 .and. n_ww_mols >= 4) then
      call ensure_omp_buffer(nat3, nthreads)
      !$omp parallel default(none) &
      !$omp shared(n_ww_mols, ww_iw_start, ww_start, ww_end, ww_j, nat_solute, nat3, &
      !$omp        x, d, d_omp, calc_energy, aOO, bOO, qOO, qOH, qHH, nthreads, &
      !$omp        rcut2_eff, use_rcut) &
      !$omp private(m, iw, iO, i_start, i_end, base, nlen, k, jO, jO_c, &
      !$omp         xiO, yiO, ziO, xiH1, yiH1, ziH1, xiH2, yiH2, ziH2, &
      !$omp         fiOx, fiOy, fiOz, fiH1x, fiH1y, fiH1z, fiH2x, fiH2y, fiH2z, &
      !$omp         xjO, yjO, zjO, xjH1, yjH1, zjH1, xjH2, yjH2, zjH2, &
      !$omp         fjOx, fjOy, fjOz, fjH1x, fjH1y, fjH1z, fjH2x, fjH2y, fjH2z, &
      !$omp         ciOx, ciOy, ciOz, ciH1x, ciH1y, ciH1z, ciH2x, ciH2y, ciH2z, &
      !$omp         eel_c, evdw_c, dx, dy, dz, d2_oo, msk, r2, inv_r, r6, vel, va, vb, dv, &
      !$omp         fx, fy, fz, sOx, sOy, sOz, sH1x, sH1y, sH1z, sH2x, sH2y, sH2z, &
      !$omp         fOx, fOy, fOz, fH1x, fH1y, fH1z, fH2x, fH2y, fH2z, etot, &
      !$omp         tid, idx_d, t) &
      !$omp reduction(+:eel_acc, evdw_acc)
      tid = omp_get_thread_num() + 1
      d_omp(1:nat3, tid) = 0.0_dp

      !$omp do schedule(dynamic, 8)
      do m = 1, n_ww_mols
        i_start = ww_start(m)
        i_end   = ww_end(m)
        if (i_start > i_end) cycle

        iw = ww_iw_start + m - 1
        iO = (nat_solute + 3 * (iw - 1)) * 3 + 1
        xiO  = x(iO);     yiO  = x(iO + 1); ziO  = x(iO + 2)
        xiH1 = x(iO + 3); yiH1 = x(iO + 4); ziH1 = x(iO + 5)
        xiH2 = x(iO + 6); yiH2 = x(iO + 7); ziH2 = x(iO + 8)

        fiOx  = 0.0_dp; fiOy  = 0.0_dp; fiOz  = 0.0_dp
        fiH1x = 0.0_dp; fiH1y = 0.0_dp; fiH1z = 0.0_dp
        fiH2x = 0.0_dp; fiH2y = 0.0_dp; fiH2z = 0.0_dp

        do base = i_start - 1, i_end - 1, NB_CHUNK
          nlen = min(NB_CHUNK, i_end - base)
          do k = 1, nlen
            jO = ww_j(base + k) * 3 - 2
            jO_c(k) = jO
            xjO(k)  = x(jO);     yjO(k)  = x(jO + 1); zjO(k)  = x(jO + 2)
            xjH1(k) = x(jO + 3); yjH1(k) = x(jO + 4); zjH1(k) = x(jO + 5)
            xjH2(k) = x(jO + 6); yjH2(k) = x(jO + 7); zjH2(k) = x(jO + 8)
          end do

          if (calc_energy) then
            !$omp simd
            do k = 1, nlen
              dx = xjO(k) - xiO; dy = yjO(k) - yiO; dz = zjO(k) - ziO
              d2_oo = dx*dx + dy*dy + dz*dz
              r2 = 1.0_dp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
              vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
              dv = r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = fx; sOy = fy; sOz = fz
              fOx = fx; fOy = fy; fOz = fz
              etot = vel; evdw_c(k) = va - vb
              msk = 1.0_dp
              if (use_rcut) msk = merge(1.0_dp, 0.0_dp, d2_oo <= rcut2_eff)

              dx = xjH1(k) - xiO; dy = yjH1(k) - yiO; dz = zjH1(k) - ziO
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH1x = fx; fH1y = fy; fH1z = fz
              etot = etot + vel

              dx = xjH2(k) - xiO; dy = yjH2(k) - yiO; dz = zjH2(k) - ziO
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH2x = fx; fH2y = fy; fH2z = fz
              etot = etot + vel

              dx = xjO(k) - xiH1; dy = yjO(k) - yiH1; dz = zjO(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = fx; sH1y = fy; sH1z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
              etot = etot + vel

              dx = xjH1(k) - xiH1; dy = yjH1(k) - yiH1; dz = zjH1(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
              etot = etot + vel

              dx = xjH2(k) - xiH1; dy = yjH2(k) - yiH1; dz = zjH2(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
              etot = etot + vel

              dx = xjO(k) - xiH2; dy = yjO(k) - yiH2; dz = zjO(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = fx; sH2y = fy; sH2z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
              etot = etot + vel

              dx = xjH1(k) - xiH2; dy = yjH1(k) - yiH2; dz = zjH1(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
              etot = etot + vel

              dx = xjH2(k) - xiH2; dy = yjH2(k) - yiH2; dz = zjH2(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
              etot = etot + vel

              if (use_rcut) then
                ciOx(k)   = sOx * msk;  ciOy(k)   = sOy * msk;  ciOz(k)   = sOz * msk
                ciH1x(k)  = sH1x * msk; ciH1y(k)  = sH1y * msk; ciH1z(k)  = sH1z * msk
                ciH2x(k)  = sH2x * msk; ciH2y(k)  = sH2y * msk; ciH2z(k)  = sH2z * msk
                fjOx(k)   = fOx * msk;  fjOy(k)   = fOy * msk;  fjOz(k)   = fOz * msk
                fjH1x(k)  = fH1x * msk; fjH1y(k)  = fH1y * msk; fjH1z(k)  = fH1z * msk
                fjH2x(k)  = fH2x * msk; fjH2y(k)  = fH2y * msk; fjH2z(k)  = fH2z * msk
                eel_c(k)  = etot * msk
                evdw_c(k) = evdw_c(k) * msk
              else
                ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
                ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
                ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
                fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
                fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
                fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
                eel_c(k) = etot
              end if
            end do

            do k = 1, nlen
              fiOx  = fiOx  + ciOx(k);  fiOy  = fiOy  + ciOy(k);  fiOz  = fiOz  + ciOz(k)
              fiH1x = fiH1x + ciH1x(k); fiH1y = fiH1y + ciH1y(k); fiH1z = fiH1z + ciH1z(k)
              fiH2x = fiH2x + ciH2x(k); fiH2y = fiH2y + ciH2y(k); fiH2z = fiH2z + ciH2z(k)
              eel_acc  = eel_acc  + eel_c(k)
              evdw_acc = evdw_acc + evdw_c(k)
              jO = jO_c(k)
              d_omp(jO    , tid) = d_omp(jO    , tid) + fjOx(k)
              d_omp(jO + 1, tid) = d_omp(jO + 1, tid) + fjOy(k)
              d_omp(jO + 2, tid) = d_omp(jO + 2, tid) + fjOz(k)
              d_omp(jO + 3, tid) = d_omp(jO + 3, tid) + fjH1x(k)
              d_omp(jO + 4, tid) = d_omp(jO + 4, tid) + fjH1y(k)
              d_omp(jO + 5, tid) = d_omp(jO + 5, tid) + fjH1z(k)
              d_omp(jO + 6, tid) = d_omp(jO + 6, tid) + fjH2x(k)
              d_omp(jO + 7, tid) = d_omp(jO + 7, tid) + fjH2y(k)
              d_omp(jO + 8, tid) = d_omp(jO + 8, tid) + fjH2z(k)
            end do
          else
            !$omp simd
            do k = 1, nlen
              dx = xjO(k) - xiO; dy = yjO(k) - yiO; dz = zjO(k) - ziO
              d2_oo = dx*dx + dy*dy + dz*dz
              r2 = 1.0_dp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
              vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
              dv = r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = fx; sOy = fy; sOz = fz
              fOx = fx; fOy = fy; fOz = fz
              msk = 1.0_dp
              if (use_rcut) msk = merge(1.0_dp, 0.0_dp, d2_oo <= rcut2_eff)

              dx = xjH1(k) - xiO; dy = yjH1(k) - yiO; dz = zjH1(k) - ziO
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH1x = fx; fH1y = fy; fH1z = fz

              dx = xjH2(k) - xiO; dy = yjH2(k) - yiO; dz = zjH2(k) - ziO
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH2x = fx; fH2y = fy; fH2z = fz

              dx = xjO(k) - xiH1; dy = yjO(k) - yiH1; dz = zjO(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = fx; sH1y = fy; sH1z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

              dx = xjH1(k) - xiH1; dy = yjH1(k) - yiH1; dz = zjH1(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

              dx = xjH2(k) - xiH1; dy = yjH2(k) - yiH1; dz = zjH2(k) - ziH1
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

              dx = xjO(k) - xiH2; dy = yjO(k) - yiH2; dz = zjO(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = fx; sH2y = fy; sH2z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

              dx = xjH1(k) - xiH2; dy = yjH1(k) - yiH2; dz = zjH1(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

              dx = xjH2(k) - xiH2; dy = yjH2(k) - yiH2; dz = zjH2(k) - ziH2
              r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

              if (use_rcut) then
                ciOx(k)  = sOx * msk;  ciOy(k)  = sOy * msk;  ciOz(k)  = sOz * msk
                ciH1x(k) = sH1x * msk; ciH1y(k) = sH1y * msk; ciH1z(k) = sH1z * msk
                ciH2x(k) = sH2x * msk; ciH2y(k) = sH2y * msk; ciH2z(k) = sH2z * msk
                fjOx(k)  = fOx * msk;  fjOy(k)  = fOy * msk;  fjOz(k)  = fOz * msk
                fjH1x(k) = fH1x * msk; fjH1y(k) = fH1y * msk; fjH1z(k) = fH1z * msk
                fjH2x(k) = fH2x * msk; fjH2y(k) = fH2y * msk; fjH2z(k) = fH2z * msk
              else
                ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
                ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
                ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
                fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
                fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
                fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
              end if
            end do

            do k = 1, nlen
              fiOx  = fiOx  + ciOx(k);  fiOy  = fiOy  + ciOy(k);  fiOz  = fiOz  + ciOz(k)
              fiH1x = fiH1x + ciH1x(k); fiH1y = fiH1y + ciH1y(k); fiH1z = fiH1z + ciH1z(k)
              fiH2x = fiH2x + ciH2x(k); fiH2y = fiH2y + ciH2y(k); fiH2z = fiH2z + ciH2z(k)
              jO = jO_c(k)
              d_omp(jO    , tid) = d_omp(jO    , tid) + fjOx(k)
              d_omp(jO + 1, tid) = d_omp(jO + 1, tid) + fjOy(k)
              d_omp(jO + 2, tid) = d_omp(jO + 2, tid) + fjOz(k)
              d_omp(jO + 3, tid) = d_omp(jO + 3, tid) + fjH1x(k)
              d_omp(jO + 4, tid) = d_omp(jO + 4, tid) + fjH1y(k)
              d_omp(jO + 5, tid) = d_omp(jO + 5, tid) + fjH1z(k)
              d_omp(jO + 6, tid) = d_omp(jO + 6, tid) + fjH2x(k)
              d_omp(jO + 7, tid) = d_omp(jO + 7, tid) + fjH2y(k)
              d_omp(jO + 8, tid) = d_omp(jO + 8, tid) + fjH2z(k)
            end do
          end if
        end do

        d_omp(iO    , tid) = d_omp(iO    , tid) - fiOx
        d_omp(iO + 1, tid) = d_omp(iO + 1, tid) - fiOy
        d_omp(iO + 2, tid) = d_omp(iO + 2, tid) - fiOz
        d_omp(iO + 3, tid) = d_omp(iO + 3, tid) - fiH1x
        d_omp(iO + 4, tid) = d_omp(iO + 4, tid) - fiH1y
        d_omp(iO + 5, tid) = d_omp(iO + 5, tid) - fiH1z
        d_omp(iO + 6, tid) = d_omp(iO + 6, tid) - fiH2x
        d_omp(iO + 7, tid) = d_omp(iO + 7, tid) - fiH2y
        d_omp(iO + 8, tid) = d_omp(iO + 8, tid) - fiH2z
      end do
      !$omp end do

      !$omp do schedule(static)
      do idx_d = 1, nat3
        do t = 1, nthreads
          d(idx_d) = d(idx_d) + d_omp(idx_d, t)
        end do
      end do
      !$omp end do
      !$omp end parallel

      if (calc_energy) then
        e_el  = e_el  + eel_acc
        e_vdw = e_vdw + evdw_acc
      end if
      return
    end if
#endif

    do m = 1, n_ww_mols
      i_start = ww_start(m)
      i_end   = ww_end(m)
      if (i_start > i_end) cycle

      iw = ww_iw_start + m - 1
      iO = (nat_solute + 3 * (iw - 1)) * 3 + 1
      xiO  = x(iO);     yiO  = x(iO + 1); ziO  = x(iO + 2)
      xiH1 = x(iO + 3); yiH1 = x(iO + 4); ziH1 = x(iO + 5)
      xiH2 = x(iO + 6); yiH2 = x(iO + 7); ziH2 = x(iO + 8)

      fiOx  = 0.0_dp; fiOy  = 0.0_dp; fiOz  = 0.0_dp
      fiH1x = 0.0_dp; fiH1y = 0.0_dp; fiH1z = 0.0_dp
      fiH2x = 0.0_dp; fiH2y = 0.0_dp; fiH2z = 0.0_dp

      do base = i_start - 1, i_end - 1, NB_CHUNK
        nlen = min(NB_CHUNK, i_end - base)
        do k = 1, nlen
          jO = ww_j(base + k) * 3 - 2
          jO_c(k) = jO
          xjO(k)  = x(jO);     yjO(k)  = x(jO + 1); zjO(k)  = x(jO + 2)
          xjH1(k) = x(jO + 3); yjH1(k) = x(jO + 4); zjH1(k) = x(jO + 5)
          xjH2(k) = x(jO + 6); yjH2(k) = x(jO + 7); zjH2(k) = x(jO + 8)
        end do

        if (calc_energy) then
          !$omp simd
          do k = 1, nlen
            dx = xjO(k) - xiO; dy = yjO(k) - yiO; dz = zjO(k) - ziO
            d2_oo = dx*dx + dy*dy + dz*dz
            r2 = 1.0_dp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
            vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
            dv = r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = fx; sOy = fy; sOz = fz
            fOx = fx; fOy = fy; fOz = fz
            etot = vel; evdw_c(k) = va - vb
            msk = 1.0_dp
            if (use_rcut) msk = merge(1.0_dp, 0.0_dp, d2_oo <= rcut2_eff)

            dx = xjH1(k) - xiO; dy = yjH1(k) - yiO; dz = zjH1(k) - ziO
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH1x = fx; fH1y = fy; fH1z = fz
            etot = etot + vel

            dx = xjH2(k) - xiO; dy = yjH2(k) - yiO; dz = zjH2(k) - ziO
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH2x = fx; fH2y = fy; fH2z = fz
            etot = etot + vel

            dx = xjO(k) - xiH1; dy = yjO(k) - yiH1; dz = zjO(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = fx; sH1y = fy; sH1z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
            etot = etot + vel

            dx = xjH1(k) - xiH1; dy = yjH1(k) - yiH1; dz = zjH1(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
            etot = etot + vel

            dx = xjH2(k) - xiH1; dy = yjH2(k) - yiH1; dz = zjH2(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
            etot = etot + vel

            dx = xjO(k) - xiH2; dy = yjO(k) - yiH2; dz = zjO(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = fx; sH2y = fy; sH2z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
            etot = etot + vel

            dx = xjH1(k) - xiH2; dy = yjH1(k) - yiH2; dz = zjH1(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
            etot = etot + vel

            dx = xjH2(k) - xiH2; dy = yjH2(k) - yiH2; dz = zjH2(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
            etot = etot + vel

            if (use_rcut) then
              ciOx(k)   = sOx * msk;  ciOy(k)   = sOy * msk;  ciOz(k)   = sOz * msk
              ciH1x(k)  = sH1x * msk; ciH1y(k)  = sH1y * msk; ciH1z(k)  = sH1z * msk
              ciH2x(k)  = sH2x * msk; ciH2y(k)  = sH2y * msk; ciH2z(k)  = sH2z * msk
              fjOx(k)   = fOx * msk;  fjOy(k)   = fOy * msk;  fjOz(k)   = fOz * msk
              fjH1x(k)  = fH1x * msk; fjH1y(k)  = fH1y * msk; fjH1z(k)  = fH1z * msk
              fjH2x(k)  = fH2x * msk; fjH2y(k)  = fH2y * msk; fjH2z(k)  = fH2z * msk
              eel_c(k)  = etot * msk
              evdw_c(k) = evdw_c(k) * msk
            else
              ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
              ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
              ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
              fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
              fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
              fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
              eel_c(k) = etot
            end if
          end do

          do k = 1, nlen
            fiOx  = fiOx  + ciOx(k);  fiOy  = fiOy  + ciOy(k);  fiOz  = fiOz  + ciOz(k)
            fiH1x = fiH1x + ciH1x(k); fiH1y = fiH1y + ciH1y(k); fiH1z = fiH1z + ciH1z(k)
            fiH2x = fiH2x + ciH2x(k); fiH2y = fiH2y + ciH2y(k); fiH2z = fiH2z + ciH2z(k)
            eel_acc  = eel_acc  + eel_c(k)
            evdw_acc = evdw_acc + evdw_c(k)
            jO = jO_c(k)
            d(jO    ) = d(jO    ) + fjOx(k)
            d(jO + 1) = d(jO + 1) + fjOy(k)
            d(jO + 2) = d(jO + 2) + fjOz(k)
            d(jO + 3) = d(jO + 3) + fjH1x(k)
            d(jO + 4) = d(jO + 4) + fjH1y(k)
            d(jO + 5) = d(jO + 5) + fjH1z(k)
            d(jO + 6) = d(jO + 6) + fjH2x(k)
            d(jO + 7) = d(jO + 7) + fjH2y(k)
            d(jO + 8) = d(jO + 8) + fjH2z(k)
          end do
        else
          !$omp simd
          do k = 1, nlen
            dx = xjO(k) - xiO; dy = yjO(k) - yiO; dz = zjO(k) - ziO
            d2_oo = dx*dx + dy*dy + dz*dz
            r2 = 1.0_dp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
            vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
            dv = r2 * (-vel - 12.0_dp * va + 6.0_dp * vb)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = fx; sOy = fy; sOz = fz
            fOx = fx; fOy = fy; fOz = fz
            msk = 1.0_dp
            if (use_rcut) msk = merge(1.0_dp, 0.0_dp, d2_oo <= rcut2_eff)

            dx = xjH1(k) - xiO; dy = yjH1(k) - yiO; dz = zjH1(k) - ziO
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH1x = fx; fH1y = fy; fH1z = fz

            dx = xjH2(k) - xiO; dy = yjH2(k) - yiO; dz = zjH2(k) - ziO
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH2x = fx; fH2y = fy; fH2z = fz

            dx = xjO(k) - xiH1; dy = yjO(k) - yiH1; dz = zjO(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = fx; sH1y = fy; sH1z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

            dx = xjH1(k) - xiH1; dy = yjH1(k) - yiH1; dz = zjH1(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

            dx = xjH2(k) - xiH1; dy = yjH2(k) - yiH1; dz = zjH2(k) - ziH1
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

            dx = xjO(k) - xiH2; dy = yjO(k) - yiH2; dz = zjO(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = fx; sH2y = fy; sH2z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

            dx = xjH1(k) - xiH2; dy = yjH1(k) - yiH2; dz = zjH1(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

            dx = xjH2(k) - xiH2; dy = yjH2(k) - yiH2; dz = zjH2(k) - ziH2
            r2 = 1.0_dp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

            if (use_rcut) then
              ciOx(k)  = sOx * msk;  ciOy(k)  = sOy * msk;  ciOz(k)  = sOz * msk
              ciH1x(k) = sH1x * msk; ciH1y(k) = sH1y * msk; ciH1z(k) = sH1z * msk
              ciH2x(k) = sH2x * msk; ciH2y(k) = sH2y * msk; ciH2z(k) = sH2z * msk
              fjOx(k)  = fOx * msk;  fjOy(k)  = fOy * msk;  fjOz(k)  = fOz * msk
              fjH1x(k) = fH1x * msk; fjH1y(k) = fH1y * msk; fjH1z(k) = fH1z * msk
              fjH2x(k) = fH2x * msk; fjH2y(k) = fH2y * msk; fjH2z(k) = fH2z * msk
            else
              ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
              ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
              ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
              fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
              fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
              fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
            end if
          end do

          do k = 1, nlen
            fiOx  = fiOx  + ciOx(k);  fiOy  = fiOy  + ciOy(k);  fiOz  = fiOz  + ciOz(k)
            fiH1x = fiH1x + ciH1x(k); fiH1y = fiH1y + ciH1y(k); fiH1z = fiH1z + ciH1z(k)
            fiH2x = fiH2x + ciH2x(k); fiH2y = fiH2y + ciH2y(k); fiH2z = fiH2z + ciH2z(k)
            jO = jO_c(k)
            d(jO    ) = d(jO    ) + fjOx(k)
            d(jO + 1) = d(jO + 1) + fjOy(k)
            d(jO + 2) = d(jO + 2) + fjOz(k)
            d(jO + 3) = d(jO + 3) + fjH1x(k)
            d(jO + 4) = d(jO + 4) + fjH1y(k)
            d(jO + 5) = d(jO + 5) + fjH1z(k)
            d(jO + 6) = d(jO + 6) + fjH2x(k)
            d(jO + 7) = d(jO + 7) + fjH2y(k)
            d(jO + 8) = d(jO + 8) + fjH2z(k)
          end do
        end if
      end do

      d(iO    ) = d(iO    ) - fiOx
      d(iO + 1) = d(iO + 1) - fiOy
      d(iO + 2) = d(iO + 2) - fiOz
      d(iO + 3) = d(iO + 3) - fiH1x
      d(iO + 4) = d(iO + 4) - fiH1y
      d(iO + 5) = d(iO + 5) - fiH1z
      d(iO + 6) = d(iO + 6) - fiH2x
      d(iO + 7) = d(iO + 7) - fiH2y
      d(iO + 8) = d(iO + 8) - fiH2z
    end do

    if (calc_energy) then
      e_el  = e_el  + eel_acc
      e_vdw = e_vdw + evdw_acc
    end if
  end subroutine nonbond_ww_spc_fast_dp

  ! ---------------------------------------------------------------------------
  ! SPC water-water chunked SIMD kernel (mixed precision: FP32 compute, FP64 accum)
  ! Zero scalar FP reductions in the SIMD compute loop; every pair accumulates
  ! forces and energies directly in FP64 during scatter.
  ! ---------------------------------------------------------------------------
  subroutine nonbond_ww_spc_fast_sp(x, d, nat3, nat_solute, e_el, e_vdw, calc_energy, &
                                    rcut, use_rcut)
    real(dp), intent(in)    :: x(:)
    real(dp), intent(inout) :: d(:)
    integer, intent(in)     :: nat3, nat_solute
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, use_rcut
    real(dp), intent(in)    :: rcut

    integer :: m, iw, iO, i_start, i_end, base, nlen, k, jO
    integer :: jO_c(NB_CHUNK)
    real(dp) :: xiO, yiO, ziO
    real(sp) :: dH1x, dH1y, dH1z, dH2x, dH2y, dH2z
    real(dp) :: fiOx, fiOy, fiOz, fiH1x, fiH1y, fiH1z, fiH2x, fiH2y, fiH2z
    real(sp) :: rxO(NB_CHUNK), ryO(NB_CHUNK), rzO(NB_CHUNK)
    real(sp) :: rxH1(NB_CHUNK), ryH1(NB_CHUNK), rzH1(NB_CHUNK)
    real(sp) :: rxH2(NB_CHUNK), ryH2(NB_CHUNK), rzH2(NB_CHUNK)
    real(sp) :: fjOx(NB_CHUNK), fjOy(NB_CHUNK), fjOz(NB_CHUNK)
    real(sp) :: fjH1x(NB_CHUNK), fjH1y(NB_CHUNK), fjH1z(NB_CHUNK)
    real(sp) :: fjH2x(NB_CHUNK), fjH2y(NB_CHUNK), fjH2z(NB_CHUNK)
    real(sp) :: ciOx(NB_CHUNK), ciOy(NB_CHUNK), ciOz(NB_CHUNK)
    real(sp) :: ciH1x(NB_CHUNK), ciH1y(NB_CHUNK), ciH1z(NB_CHUNK)
    real(sp) :: ciH2x(NB_CHUNK), ciH2y(NB_CHUNK), ciH2z(NB_CHUNK)
    real(dp) :: eel_c(NB_CHUNK), evdw_c(NB_CHUNK)
    real(sp) :: dx, dy, dz, d2_oo, rcut2_eff, msk, r2, inv_r, r6, vel, va, vb, dv
    real(sp) :: fx, fy, fz
    real(sp) :: sOx, sOy, sOz, sH1x, sH1y, sH1z, sH2x, sH2y, sH2z
    real(sp) :: fOx, fOy, fOz, fH1x, fH1y, fH1z, fH2x, fH2y, fH2z
    real(dp) :: etot, msk_d
    real(sp) :: aOO, bOO, qOO, qOH, qHH
    real(dp) :: eel_acc, evdw_acc
#ifdef _OPENMP
    integer :: tid, nthreads, idx_d, t
#endif

    if (n_ww_mols <= 0 .or. n_ww_pairs <= 0) return

    aOO = ww_A_OO_sp
    bOO = ww_B_OO_sp
    qOO = ww_qOO_sp
    qOH = ww_qOH_sp
    qHH = ww_qHH_sp
    eel_acc   = 0.0_dp
    evdw_acc  = 0.0_dp
    rcut2_eff = real(rcut * rcut, sp)

#ifdef _OPENMP
    nthreads = omp_get_max_threads()
    if (nthreads > 1 .and. n_ww_mols >= 4) then
      call ensure_omp_buffer(nat3, nthreads)
      !$omp parallel default(none) &
      !$omp shared(n_ww_mols, ww_iw_start, ww_start, ww_end, ww_j, nat_solute, nat3, &
      !$omp        x, d, d_omp, calc_energy, aOO, bOO, qOO, qOH, qHH, ww_qOO, ww_qOH, nthreads, &
      !$omp        rcut2_eff, use_rcut) &
      !$omp private(m, iw, iO, i_start, i_end, base, nlen, k, jO, jO_c, &
      !$omp         xiO, yiO, ziO, dH1x, dH1y, dH1z, dH2x, dH2y, dH2z, &
      !$omp         fiOx, fiOy, fiOz, fiH1x, fiH1y, fiH1z, fiH2x, fiH2y, fiH2z, &
      !$omp         rxO, ryO, rzO, rxH1, ryH1, rzH1, rxH2, ryH2, rzH2, &
      !$omp         fjOx, fjOy, fjOz, fjH1x, fjH1y, fjH1z, fjH2x, fjH2y, fjH2z, &
      !$omp         ciOx, ciOy, ciOz, ciH1x, ciH1y, ciH1z, ciH2x, ciH2y, ciH2z, &
      !$omp         eel_c, evdw_c, dx, dy, dz, d2_oo, msk, msk_d, r2, inv_r, r6, vel, va, vb, dv, &
      !$omp         fx, fy, fz, sOx, sOy, sOz, sH1x, sH1y, sH1z, sH2x, sH2y, sH2z, &
      !$omp         fOx, fOy, fOz, fH1x, fH1y, fH1z, fH2x, fH2y, fH2z, etot, &
      !$omp         tid, idx_d, t) &
      !$omp reduction(+:eel_acc, evdw_acc)
      tid = omp_get_thread_num() + 1
      d_omp(1:nat3, tid) = 0.0_dp

      !$omp do schedule(dynamic, 8)
      do m = 1, n_ww_mols
        i_start = ww_start(m)
        i_end   = ww_end(m)
        if (i_start > i_end) cycle

        iw = ww_iw_start + m - 1
        iO = (nat_solute + 3 * (iw - 1)) * 3 + 1
        xiO  = x(iO); yiO  = x(iO + 1); ziO  = x(iO + 2)
        dH1x = real(x(iO + 3) - xiO, sp)
        dH1y = real(x(iO + 4) - yiO, sp)
        dH1z = real(x(iO + 5) - ziO, sp)
        dH2x = real(x(iO + 6) - xiO, sp)
        dH2y = real(x(iO + 7) - yiO, sp)
        dH2z = real(x(iO + 8) - ziO, sp)

        fiOx  = 0.0_dp; fiOy  = 0.0_dp; fiOz  = 0.0_dp
        fiH1x = 0.0_dp; fiH1y = 0.0_dp; fiH1z = 0.0_dp
        fiH2x = 0.0_dp; fiH2y = 0.0_dp; fiH2z = 0.0_dp

        do base = i_start - 1, i_end - 1, NB_CHUNK
          nlen = min(NB_CHUNK, i_end - base)
          do k = 1, nlen
            jO = ww_j(base + k) * 3 - 2
            jO_c(k) = jO
            rxO(k)  = real(x(jO    ) - xiO, sp)
            ryO(k)  = real(x(jO + 1) - yiO, sp)
            rzO(k)  = real(x(jO + 2) - ziO, sp)
            rxH1(k) = real(x(jO + 3) - xiO, sp)
            ryH1(k) = real(x(jO + 4) - yiO, sp)
            rzH1(k) = real(x(jO + 5) - ziO, sp)
            rxH2(k) = real(x(jO + 6) - xiO, sp)
            ryH2(k) = real(x(jO + 7) - yiO, sp)
            rzH2(k) = real(x(jO + 8) - ziO, sp)
          end do

          if (calc_energy) then
            !$omp simd
            do k = 1, nlen
              dx = rxO(k); dy = ryO(k); dz = rzO(k)
              d2_oo = dx*dx + dy*dy + dz*dz
              r2 = 1.0_sp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
              vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
              dv = r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = fx; sOy = fy; sOz = fz
              fOx = fx; fOy = fy; fOz = fz
              etot = ww_qOO * real(inv_r, dp); evdw_c(k) = real(va, dp) - real(vb, dp)
              msk = 1.0_sp
              if (use_rcut) msk = merge(1.0_sp, 0.0_sp, d2_oo <= rcut2_eff)

              dx = rxH1(k); dy = ryH1(k); dz = rzH1(k)
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH1x = fx; fH1y = fy; fH1z = fz
              etot = etot + ww_qOH * real(inv_r, dp)

              dx = rxH2(k); dy = ryH2(k); dz = rzH2(k)
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH2x = fx; fH2y = fy; fH2z = fz
              etot = etot + real(vel, dp)

              dx = rxO(k) - dH1x; dy = ryO(k) - dH1y; dz = rzO(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = fx; sH1y = fy; sH1z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
              etot = etot + real(vel, dp)

              dx = rxH1(k) - dH1x; dy = ryH1(k) - dH1y; dz = rzH1(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
              etot = etot + real(vel, dp)

              dx = rxH2(k) - dH1x; dy = ryH2(k) - dH1y; dz = rzH2(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
              etot = etot + real(vel, dp)

              dx = rxO(k) - dH2x; dy = ryO(k) - dH2y; dz = rzO(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qOH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = fx; sH2y = fy; sH2z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
              etot = etot + real(vel, dp)

              dx = rxH1(k) - dH2x; dy = ryH1(k) - dH2y; dz = rzH1(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
              etot = etot + real(vel, dp)

              dx = rxH2(k) - dH2x; dy = ryH2(k) - dH2y; dz = rzH2(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              vel = qHH * inv_r; dv = -r2 * vel
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
              etot = etot + real(vel, dp)

              if (use_rcut) then
                msk_d = real(msk, dp)
                ciOx(k)   = sOx * msk;  ciOy(k)   = sOy * msk;  ciOz(k)   = sOz * msk
                ciH1x(k)  = sH1x * msk; ciH1y(k)  = sH1y * msk; ciH1z(k)  = sH1z * msk
                ciH2x(k)  = sH2x * msk; ciH2y(k)  = sH2y * msk; ciH2z(k)  = sH2z * msk
                fjOx(k)   = fOx * msk;  fjOy(k)   = fOy * msk;  fjOz(k)   = fOz * msk
                fjH1x(k)  = fH1x * msk; fjH1y(k)  = fH1y * msk; fjH1z(k)  = fH1z * msk
                fjH2x(k)  = fH2x * msk; fjH2y(k)  = fH2y * msk; fjH2z(k)  = fH2z * msk
                eel_c(k)  = etot * msk_d
                evdw_c(k) = evdw_c(k) * msk_d
              else
                ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
                ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
                ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
                fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
                fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
                fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
                eel_c(k) = etot
              end if
            end do

            do k = 1, nlen
              fiOx  = fiOx  + real(ciOx(k),  dp); fiOy  = fiOy  + real(ciOy(k),  dp); fiOz  = fiOz  + real(ciOz(k),  dp)
              fiH1x = fiH1x + real(ciH1x(k), dp); fiH1y = fiH1y + real(ciH1y(k), dp); fiH1z = fiH1z + real(ciH1z(k), dp)
              fiH2x = fiH2x + real(ciH2x(k), dp); fiH2y = fiH2y + real(ciH2y(k), dp); fiH2z = fiH2z + real(ciH2z(k), dp)
              eel_acc  = eel_acc  + eel_c(k)
              evdw_acc = evdw_acc + evdw_c(k)
              jO = jO_c(k)
              d_omp(jO    , tid) = d_omp(jO    , tid) + real(fjOx(k),  dp)
              d_omp(jO + 1, tid) = d_omp(jO + 1, tid) + real(fjOy(k),  dp)
              d_omp(jO + 2, tid) = d_omp(jO + 2, tid) + real(fjOz(k),  dp)
              d_omp(jO + 3, tid) = d_omp(jO + 3, tid) + real(fjH1x(k), dp)
              d_omp(jO + 4, tid) = d_omp(jO + 4, tid) + real(fjH1y(k), dp)
              d_omp(jO + 5, tid) = d_omp(jO + 5, tid) + real(fjH1z(k), dp)
              d_omp(jO + 6, tid) = d_omp(jO + 6, tid) + real(fjH2x(k), dp)
              d_omp(jO + 7, tid) = d_omp(jO + 7, tid) + real(fjH2y(k), dp)
              d_omp(jO + 8, tid) = d_omp(jO + 8, tid) + real(fjH2z(k), dp)
            end do
          else
            !$omp simd
            do k = 1, nlen
              dx = rxO(k); dy = ryO(k); dz = rzO(k)
              d2_oo = dx*dx + dy*dy + dz*dz
              r2 = 1.0_sp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
              vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
              dv = r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = fx; sOy = fy; sOz = fz
              fOx = fx; fOy = fy; fOz = fz
              msk = 1.0_sp
              if (use_rcut) msk = merge(1.0_sp, 0.0_sp, d2_oo <= rcut2_eff)

              dx = rxH1(k); dy = ryH1(k); dz = rzH1(k)
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH1x = fx; fH1y = fy; fH1z = fz

              dx = rxH2(k); dy = ryH2(k); dz = rzH2(k)
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
              fH2x = fx; fH2y = fy; fH2z = fz

              dx = rxO(k) - dH1x; dy = ryO(k) - dH1y; dz = rzO(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = fx; sH1y = fy; sH1z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

              dx = rxH1(k) - dH1x; dy = ryH1(k) - dH1y; dz = rzH1(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

              dx = rxH2(k) - dH1x; dy = ryH2(k) - dH1y; dz = rzH2(k) - dH1z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

              dx = rxO(k) - dH2x; dy = ryO(k) - dH2y; dz = rzO(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qOH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = fx; sH2y = fy; sH2z = fz
              fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

              dx = rxH1(k) - dH2x; dy = ryH1(k) - dH2y; dz = rzH1(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

              dx = rxH2(k) - dH2x; dy = ryH2(k) - dH2y; dz = rzH2(k) - dH2z
              r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
              dv = -r2 * (qHH * inv_r)
              fx = dv * dx; fy = dv * dy; fz = dv * dz
              sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
              fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

              if (use_rcut) then
                ciOx(k)  = sOx * msk;  ciOy(k)  = sOy * msk;  ciOz(k)  = sOz * msk
                ciH1x(k) = sH1x * msk; ciH1y(k) = sH1y * msk; ciH1z(k) = sH1z * msk
                ciH2x(k) = sH2x * msk; ciH2y(k) = sH2y * msk; ciH2z(k) = sH2z * msk
                fjOx(k)  = fOx * msk;  fjOy(k)  = fOy * msk;  fjOz(k)  = fOz * msk
                fjH1x(k) = fH1x * msk; fjH1y(k) = fH1y * msk; fjH1z(k) = fH1z * msk
                fjH2x(k) = fH2x * msk; fjH2y(k) = fH2y * msk; fjH2z(k) = fH2z * msk
              else
                ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
                ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
                ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
                fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
                fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
                fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
              end if
            end do

            do k = 1, nlen
              fiOx  = fiOx  + real(ciOx(k),  dp); fiOy  = fiOy  + real(ciOy(k),  dp); fiOz  = fiOz  + real(ciOz(k),  dp)
              fiH1x = fiH1x + real(ciH1x(k), dp); fiH1y = fiH1y + real(ciH1y(k), dp); fiH1z = fiH1z + real(ciH1z(k), dp)
              fiH2x = fiH2x + real(ciH2x(k), dp); fiH2y = fiH2y + real(ciH2y(k), dp); fiH2z = fiH2z + real(ciH2z(k), dp)
              jO = jO_c(k)
              d_omp(jO    , tid) = d_omp(jO    , tid) + real(fjOx(k),  dp)
              d_omp(jO + 1, tid) = d_omp(jO + 1, tid) + real(fjOy(k),  dp)
              d_omp(jO + 2, tid) = d_omp(jO + 2, tid) + real(fjOz(k),  dp)
              d_omp(jO + 3, tid) = d_omp(jO + 3, tid) + real(fjH1x(k), dp)
              d_omp(jO + 4, tid) = d_omp(jO + 4, tid) + real(fjH1y(k), dp)
              d_omp(jO + 5, tid) = d_omp(jO + 5, tid) + real(fjH1z(k), dp)
              d_omp(jO + 6, tid) = d_omp(jO + 6, tid) + real(fjH2x(k), dp)
              d_omp(jO + 7, tid) = d_omp(jO + 7, tid) + real(fjH2y(k), dp)
              d_omp(jO + 8, tid) = d_omp(jO + 8, tid) + real(fjH2z(k), dp)
            end do
          end if
        end do

        d_omp(iO    , tid) = d_omp(iO    , tid) - fiOx
        d_omp(iO + 1, tid) = d_omp(iO + 1, tid) - fiOy
        d_omp(iO + 2, tid) = d_omp(iO + 2, tid) - fiOz
        d_omp(iO + 3, tid) = d_omp(iO + 3, tid) - fiH1x
        d_omp(iO + 4, tid) = d_omp(iO + 4, tid) - fiH1y
        d_omp(iO + 5, tid) = d_omp(iO + 5, tid) - fiH1z
        d_omp(iO + 6, tid) = d_omp(iO + 6, tid) - fiH2x
        d_omp(iO + 7, tid) = d_omp(iO + 7, tid) - fiH2y
        d_omp(iO + 8, tid) = d_omp(iO + 8, tid) - fiH2z
      end do
      !$omp end do

      !$omp do schedule(static)
      do idx_d = 1, nat3
        do t = 1, nthreads
          d(idx_d) = d(idx_d) + d_omp(idx_d, t)
        end do
      end do
      !$omp end do
      !$omp end parallel

      if (calc_energy) then
        e_el  = e_el  + eel_acc
        e_vdw = e_vdw + evdw_acc
      end if
      return
    end if
#endif

    do m = 1, n_ww_mols
      i_start = ww_start(m)
      i_end   = ww_end(m)
      if (i_start > i_end) cycle

      iw = ww_iw_start + m - 1
      iO = (nat_solute + 3 * (iw - 1)) * 3 + 1
      xiO  = x(iO); yiO  = x(iO + 1); ziO  = x(iO + 2)
      dH1x = real(x(iO + 3) - xiO, sp)
      dH1y = real(x(iO + 4) - yiO, sp)
      dH1z = real(x(iO + 5) - ziO, sp)
      dH2x = real(x(iO + 6) - xiO, sp)
      dH2y = real(x(iO + 7) - yiO, sp)
      dH2z = real(x(iO + 8) - ziO, sp)

      fiOx  = 0.0_dp; fiOy  = 0.0_dp; fiOz  = 0.0_dp
      fiH1x = 0.0_dp; fiH1y = 0.0_dp; fiH1z = 0.0_dp
      fiH2x = 0.0_dp; fiH2y = 0.0_dp; fiH2z = 0.0_dp

      do base = i_start - 1, i_end - 1, NB_CHUNK
        nlen = min(NB_CHUNK, i_end - base)
        do k = 1, nlen
          jO = ww_j(base + k) * 3 - 2
          jO_c(k) = jO
          rxO(k)  = real(x(jO    ) - xiO, sp)
          ryO(k)  = real(x(jO + 1) - yiO, sp)
          rzO(k)  = real(x(jO + 2) - ziO, sp)
          rxH1(k) = real(x(jO + 3) - xiO, sp)
          ryH1(k) = real(x(jO + 4) - yiO, sp)
          rzH1(k) = real(x(jO + 5) - ziO, sp)
          rxH2(k) = real(x(jO + 6) - xiO, sp)
          ryH2(k) = real(x(jO + 7) - yiO, sp)
          rzH2(k) = real(x(jO + 8) - ziO, sp)
        end do

        if (calc_energy) then
          !$omp simd
          do k = 1, nlen
            dx = rxO(k); dy = ryO(k); dz = rzO(k)
            d2_oo = dx*dx + dy*dy + dz*dz
            r2 = 1.0_sp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
            vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
            dv = r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = fx; sOy = fy; sOz = fz
            fOx = fx; fOy = fy; fOz = fz
            etot = ww_qOO * real(inv_r, dp); evdw_c(k) = real(va, dp) - real(vb, dp)
            msk = 1.0_sp
            if (use_rcut) msk = merge(1.0_sp, 0.0_sp, d2_oo <= rcut2_eff)

            dx = rxH1(k); dy = ryH1(k); dz = rzH1(k)
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH1x = fx; fH1y = fy; fH1z = fz
            etot = etot + real(vel, dp)

            dx = rxH2(k); dy = ryH2(k); dz = rzH2(k)
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH2x = fx; fH2y = fy; fH2z = fz
            etot = etot + real(vel, dp)

            dx = rxO(k) - dH1x; dy = ryO(k) - dH1y; dz = rzO(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = fx; sH1y = fy; sH1z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
            etot = etot + real(vel, dp)

            dx = rxH1(k) - dH1x; dy = ryH1(k) - dH1y; dz = rzH1(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
            etot = etot + real(vel, dp)

            dx = rxH2(k) - dH1x; dy = ryH2(k) - dH1y; dz = rzH2(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
            etot = etot + real(vel, dp)

            dx = rxO(k) - dH2x; dy = ryO(k) - dH2y; dz = rzO(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qOH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = fx; sH2y = fy; sH2z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz
            etot = etot + real(vel, dp)

            dx = rxH1(k) - dH2x; dy = ryH1(k) - dH2y; dz = rzH1(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz
            etot = etot + real(vel, dp)

            dx = rxH2(k) - dH2x; dy = ryH2(k) - dH2y; dz = rzH2(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            vel = qHH * inv_r; dv = -r2 * vel
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz
            etot = etot + real(vel, dp)

            if (use_rcut) then
              msk_d = real(msk, dp)
              ciOx(k)   = sOx * msk;  ciOy(k)   = sOy * msk;  ciOz(k)   = sOz * msk
              ciH1x(k)  = sH1x * msk; ciH1y(k)  = sH1y * msk; ciH1z(k)  = sH1z * msk
              ciH2x(k)  = sH2x * msk; ciH2y(k)  = sH2y * msk; ciH2z(k)  = sH2z * msk
              fjOx(k)   = fOx * msk;  fjOy(k)   = fOy * msk;  fjOz(k)   = fOz * msk
              fjH1x(k)  = fH1x * msk; fjH1y(k)  = fH1y * msk; fjH1z(k)  = fH1z * msk
              fjH2x(k)  = fH2x * msk; fjH2y(k)  = fH2y * msk; fjH2z(k)  = fH2z * msk
              eel_c(k)  = etot * msk_d
              evdw_c(k) = evdw_c(k) * msk_d
            else
              ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
              ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
              ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
              fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
              fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
              fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
              eel_c(k) = etot
            end if
          end do

          do k = 1, nlen
            fiOx  = fiOx  + real(ciOx(k),  dp); fiOy  = fiOy  + real(ciOy(k),  dp); fiOz  = fiOz  + real(ciOz(k),  dp)
            fiH1x = fiH1x + real(ciH1x(k), dp); fiH1y = fiH1y + real(ciH1y(k), dp); fiH1z = fiH1z + real(ciH1z(k), dp)
            fiH2x = fiH2x + real(ciH2x(k), dp); fiH2y = fiH2y + real(ciH2y(k), dp); fiH2z = fiH2z + real(ciH2z(k), dp)
            eel_acc  = eel_acc  + eel_c(k)
            evdw_acc = evdw_acc + evdw_c(k)
            jO = jO_c(k)
            d(jO    ) = d(jO    ) + real(fjOx(k),  dp)
            d(jO + 1) = d(jO + 1) + real(fjOy(k),  dp)
            d(jO + 2) = d(jO + 2) + real(fjOz(k),  dp)
            d(jO + 3) = d(jO + 3) + real(fjH1x(k), dp)
            d(jO + 4) = d(jO + 4) + real(fjH1y(k), dp)
            d(jO + 5) = d(jO + 5) + real(fjH1z(k), dp)
            d(jO + 6) = d(jO + 6) + real(fjH2x(k), dp)
            d(jO + 7) = d(jO + 7) + real(fjH2y(k), dp)
            d(jO + 8) = d(jO + 8) + real(fjH2z(k), dp)
          end do
        else
          !$omp simd
          do k = 1, nlen
            dx = rxO(k); dy = ryO(k); dz = rzO(k)
            d2_oo = dx*dx + dy*dy + dz*dz
            r2 = 1.0_sp / d2_oo; inv_r = sqrt(r2); r6 = r2*r2*r2
            vel = qOO * inv_r; va = aOO * (r6*r6); vb = bOO * r6
            dv = r2 * (-vel - 12.0_sp * va + 6.0_sp * vb)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = fx; sOy = fy; sOz = fz
            fOx = fx; fOy = fy; fOz = fz
            msk = 1.0_sp
            if (use_rcut) msk = merge(1.0_sp, 0.0_sp, d2_oo <= rcut2_eff)

            dx = rxH1(k); dy = ryH1(k); dz = rzH1(k)
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH1x = fx; fH1y = fy; fH1z = fz

            dx = rxH2(k); dy = ryH2(k); dz = rzH2(k)
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sOx = sOx + fx; sOy = sOy + fy; sOz = sOz + fz
            fH2x = fx; fH2y = fy; fH2z = fz

            dx = rxO(k) - dH1x; dy = ryO(k) - dH1y; dz = rzO(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = fx; sH1y = fy; sH1z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

            dx = rxH1(k) - dH1x; dy = ryH1(k) - dH1y; dz = rzH1(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

            dx = rxH2(k) - dH1x; dy = ryH2(k) - dH1y; dz = rzH2(k) - dH1z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH1x = sH1x + fx; sH1y = sH1y + fy; sH1z = sH1z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

            dx = rxO(k) - dH2x; dy = ryO(k) - dH2y; dz = rzO(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qOH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = fx; sH2y = fy; sH2z = fz
            fOx = fOx + fx; fOy = fOy + fy; fOz = fOz + fz

            dx = rxH1(k) - dH2x; dy = ryH1(k) - dH2y; dz = rzH1(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH1x = fH1x + fx; fH1y = fH1y + fy; fH1z = fH1z + fz

            dx = rxH2(k) - dH2x; dy = ryH2(k) - dH2y; dz = rzH2(k) - dH2z
            r2 = 1.0_sp / (dx*dx + dy*dy + dz*dz); inv_r = sqrt(r2)
            dv = -r2 * (qHH * inv_r)
            fx = dv * dx; fy = dv * dy; fz = dv * dz
            sH2x = sH2x + fx; sH2y = sH2y + fy; sH2z = sH2z + fz
            fH2x = fH2x + fx; fH2y = fH2y + fy; fH2z = fH2z + fz

            if (use_rcut) then
              ciOx(k)  = sOx * msk;  ciOy(k)  = sOy * msk;  ciOz(k)  = sOz * msk
              ciH1x(k) = sH1x * msk; ciH1y(k) = sH1y * msk; ciH1z(k) = sH1z * msk
              ciH2x(k) = sH2x * msk; ciH2y(k) = sH2y * msk; ciH2z(k) = sH2z * msk
              fjOx(k)  = fOx * msk;  fjOy(k)  = fOy * msk;  fjOz(k)  = fOz * msk
              fjH1x(k) = fH1x * msk; fjH1y(k) = fH1y * msk; fjH1z(k) = fH1z * msk
              fjH2x(k) = fH2x * msk; fjH2y(k) = fH2y * msk; fjH2z(k) = fH2z * msk
            else
              ciOx(k)  = sOx;  ciOy(k)  = sOy;  ciOz(k)  = sOz
              ciH1x(k) = sH1x; ciH1y(k) = sH1y; ciH1z(k) = sH1z
              ciH2x(k) = sH2x; ciH2y(k) = sH2y; ciH2z(k) = sH2z
              fjOx(k)  = fOx;  fjOy(k)  = fOy;  fjOz(k)  = fOz
              fjH1x(k) = fH1x; fjH1y(k) = fH1y; fjH1z(k) = fH1z
              fjH2x(k) = fH2x; fjH2y(k) = fH2y; fjH2z(k) = fH2z
            end if
          end do

          do k = 1, nlen
            fiOx  = fiOx  + real(ciOx(k),  dp); fiOy  = fiOy  + real(ciOy(k),  dp); fiOz  = fiOz  + real(ciOz(k),  dp)
            fiH1x = fiH1x + real(ciH1x(k), dp); fiH1y = fiH1y + real(ciH1y(k), dp); fiH1z = fiH1z + real(ciH1z(k), dp)
            fiH2x = fiH2x + real(ciH2x(k), dp); fiH2y = fiH2y + real(ciH2y(k), dp); fiH2z = fiH2z + real(ciH2z(k), dp)
            jO = jO_c(k)
            d(jO    ) = d(jO    ) + real(fjOx(k),  dp)
            d(jO + 1) = d(jO + 1) + real(fjOy(k),  dp)
            d(jO + 2) = d(jO + 2) + real(fjOz(k),  dp)
            d(jO + 3) = d(jO + 3) + real(fjH1x(k), dp)
            d(jO + 4) = d(jO + 4) + real(fjH1y(k), dp)
            d(jO + 5) = d(jO + 5) + real(fjH1z(k), dp)
            d(jO + 6) = d(jO + 6) + real(fjH2x(k), dp)
            d(jO + 7) = d(jO + 7) + real(fjH2y(k), dp)
            d(jO + 8) = d(jO + 8) + real(fjH2z(k), dp)
          end do
        end if
      end do

      d(iO    ) = d(iO    ) - fiOx
      d(iO + 1) = d(iO + 1) - fiOy
      d(iO + 2) = d(iO + 2) - fiOz
      d(iO + 3) = d(iO + 3) - fiH1x
      d(iO + 4) = d(iO + 4) - fiH1y
      d(iO + 5) = d(iO + 5) - fiH1z
      d(iO + 6) = d(iO + 6) - fiH2x
      d(iO + 7) = d(iO + 7) - fiH2y
      d(iO + 8) = d(iO + 8) - fiH2z
    end do

    if (calc_energy) then
      e_el  = e_el  + eel_acc
      e_vdw = e_vdw + evdw_acc
    end if
  end subroutine nonbond_ww_spc_fast_sp

  ! ---------------------------------------------------------------------------
  ! Public SPC water-water kernel dispatcher
  ! ---------------------------------------------------------------------------
  subroutine nonbond_ww_spc_fast(x, d, nat3, nat_solute, e_el, e_vdw, calc_energy, mixed_prec, &
                                 rcut, use_rcut)
    real(dp), intent(in)    :: x(:)
    real(dp), intent(inout) :: d(:)
    integer, intent(in)     :: nat3, nat_solute
    real(dp), intent(inout) :: e_el, e_vdw
    logical, intent(in)     :: calc_energy, mixed_prec, use_rcut
    real(dp), intent(in)    :: rcut

    if (n_ww_mols <= 0 .or. n_ww_pairs <= 0) return
    if (mixed_prec) then
      call nonbond_ww_spc_fast_sp(x, d, nat3, nat_solute, e_el, e_vdw, calc_energy, rcut, use_rcut)
    else
      call nonbond_ww_spc_fast_dp(x, d, nat3, nat_solute, e_el, e_vdw, calc_energy, rcut, use_rcut)
    end if
  end subroutine nonbond_ww_spc_fast

  ! ---------------------------------------------------------------------------
  ! Compact active-atom LRF Taylor expansion (skips Vij/E%LRF when .not. calc_energy)
  ! ---------------------------------------------------------------------------
  subroutine lrf_taylor_fast(x, d, lrf, e_lrf, calc_energy)
    real(dp), intent(in)        :: x(:)
    real(dp), intent(inout)     :: d(:)
    type(lrf_type), intent(in)  :: lrf(:)
    real(dp), intent(inout)     :: e_lrf
    logical, intent(in)         :: calc_energy

    integer :: k, i, i3, ic
    real(dp) :: dr1, dr2, dr3, q, vij, df1, df2, df3, elrf_acc

    if (n_lrf_atoms <= 0) return

    if (calc_energy) then
      elrf_acc = 0.0_dp
#ifdef _OPENMP
      !$omp parallel do default(none) &
      !$omp shared(n_lrf_atoms, lrf_atoms, lrf_ic, lrf_q, lrf, x, d) &
      !$omp private(k, i, i3, ic, dr1, dr2, dr3, q, vij, df1, df2, df3) &
      !$omp reduction(+:elrf_acc) schedule(static)
#endif
      do k = 1, n_lrf_atoms
        i  = lrf_atoms(k)
        i3 = i * 3 - 3
        ic = lrf_ic(k)
        q  = lrf_q(k)

        dr1 = lrf(ic)%cgp_cent(1) - x(i3 + 1)
        dr2 = lrf(ic)%cgp_cent(2) - x(i3 + 2)
        dr3 = lrf(ic)%cgp_cent(3) - x(i3 + 3)

        vij = lrf(ic)%phi0 &
          + lrf(ic)%phi1(1)*dr1 + lrf(ic)%phi1(2)*dr2 + lrf(ic)%phi1(3)*dr3 &
          + 0.5_dp*(lrf(ic)%phi2(1)*dr1 + lrf(ic)%phi2(2)*dr2 + lrf(ic)%phi2(3)*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi2(4)*dr1 + lrf(ic)%phi2(5)*dr2 + lrf(ic)%phi2(6)*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi2(7)*dr1 + lrf(ic)%phi2(8)*dr2 + lrf(ic)%phi2(9)*dr3)*dr3

        elrf_acc = elrf_acc + 0.5_dp * q * vij

        df1 = lrf(ic)%phi1(1) &
          + lrf(ic)%phi2(1)*dr1 + lrf(ic)%phi2(2)*dr2 + lrf(ic)%phi2(3)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(1 )*dr1 + lrf(ic)%phi3(2 )*dr2 + lrf(ic)%phi3(3 )*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(4 )*dr1 + lrf(ic)%phi3(5 )*dr2 + lrf(ic)%phi3(6 )*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(7 )*dr1 + lrf(ic)%phi3(8 )*dr2 + lrf(ic)%phi3(9 )*dr3)*dr3
        df2 = lrf(ic)%phi1(2) &
          + lrf(ic)%phi2(4)*dr1 + lrf(ic)%phi2(5)*dr2 + lrf(ic)%phi2(6)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(10)*dr1 + lrf(ic)%phi3(11)*dr2 + lrf(ic)%phi3(12)*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(13)*dr1 + lrf(ic)%phi3(14)*dr2 + lrf(ic)%phi3(15)*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(16)*dr1 + lrf(ic)%phi3(17)*dr2 + lrf(ic)%phi3(18)*dr3)*dr3
        df3 = lrf(ic)%phi1(3) &
          + lrf(ic)%phi2(7)*dr1 + lrf(ic)%phi2(8)*dr2 + lrf(ic)%phi2(9)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(19)*dr1 + lrf(ic)%phi3(20)*dr2 + lrf(ic)%phi3(21)*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(22)*dr1 + lrf(ic)%phi3(23)*dr2 + lrf(ic)%phi3(24)*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(25)*dr1 + lrf(ic)%phi3(26)*dr2 + lrf(ic)%phi3(27)*dr3)*dr3

        d(i3 + 1) = d(i3 + 1) - q * df1
        d(i3 + 2) = d(i3 + 2) - q * df2
        d(i3 + 3) = d(i3 + 3) - q * df3
      end do
#ifdef _OPENMP
      !$omp end parallel do
#endif
      e_lrf = e_lrf + elrf_acc
    else
#ifdef _OPENMP
      !$omp parallel do default(none) &
      !$omp shared(n_lrf_atoms, lrf_atoms, lrf_ic, lrf_q, lrf, x, d) &
      !$omp private(k, i, i3, ic, dr1, dr2, dr3, q, df1, df2, df3) schedule(static)
#endif
      do k = 1, n_lrf_atoms
        i  = lrf_atoms(k)
        i3 = i * 3 - 3
        ic = lrf_ic(k)
        q  = lrf_q(k)

        dr1 = lrf(ic)%cgp_cent(1) - x(i3 + 1)
        dr2 = lrf(ic)%cgp_cent(2) - x(i3 + 2)
        dr3 = lrf(ic)%cgp_cent(3) - x(i3 + 3)

        df1 = lrf(ic)%phi1(1) &
          + lrf(ic)%phi2(1)*dr1 + lrf(ic)%phi2(2)*dr2 + lrf(ic)%phi2(3)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(1 )*dr1 + lrf(ic)%phi3(2 )*dr2 + lrf(ic)%phi3(3 )*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(4 )*dr1 + lrf(ic)%phi3(5 )*dr2 + lrf(ic)%phi3(6 )*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(7 )*dr1 + lrf(ic)%phi3(8 )*dr2 + lrf(ic)%phi3(9 )*dr3)*dr3
        df2 = lrf(ic)%phi1(2) &
          + lrf(ic)%phi2(4)*dr1 + lrf(ic)%phi2(5)*dr2 + lrf(ic)%phi2(6)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(10)*dr1 + lrf(ic)%phi3(11)*dr2 + lrf(ic)%phi3(12)*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(13)*dr1 + lrf(ic)%phi3(14)*dr2 + lrf(ic)%phi3(15)*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(16)*dr1 + lrf(ic)%phi3(17)*dr2 + lrf(ic)%phi3(18)*dr3)*dr3
        df3 = lrf(ic)%phi1(3) &
          + lrf(ic)%phi2(7)*dr1 + lrf(ic)%phi2(8)*dr2 + lrf(ic)%phi2(9)*dr3 &
          + 0.5_dp*(lrf(ic)%phi3(19)*dr1 + lrf(ic)%phi3(20)*dr2 + lrf(ic)%phi3(21)*dr3)*dr1 &
          + 0.5_dp*(lrf(ic)%phi3(22)*dr1 + lrf(ic)%phi3(23)*dr2 + lrf(ic)%phi3(24)*dr3)*dr2 &
          + 0.5_dp*(lrf(ic)%phi3(25)*dr1 + lrf(ic)%phi3(26)*dr2 + lrf(ic)%phi3(27)*dr3)*dr3

        d(i3 + 1) = d(i3 + 1) - q * df1
        d(i3 + 2) = d(i3 + 2) - q * df2
        d(i3 + 3) = d(i3 + 3) - q * df3
      end do
#ifdef _OPENMP
      !$omp end parallel do
#endif
    end if
  end subroutine lrf_taylor_fast

  ! ---------------------------------------------------------------------------
  ! Vectorized 2-state Q-atom / SPC-water kernel (standard softcore)
  ! Processes listed waters in L1-resident SoA blocks (QW2_BLK=256), loops
  ! Q-atoms over the resident block with !$omp simd reductions, and scatters
  ! water forces once per block. Water-H LJ is omitted (exact for SOLVENT_SPC).
  ! ---------------------------------------------------------------------------
  subroutine qw_spc2_kernel(nw, nbqw, nqat, iqseq, x, d, nat3, &
                            c12_o, c6_o, sc_o, q_o, q_h, lam, eqw_el, eqw_vdw)
    integer, intent(in)     :: nw, nqat, nat3
    integer(ai), intent(in) :: nbqw(nw)
    integer(ai), intent(in) :: iqseq(nqat)
    real(dp), intent(in)    :: x(nat3)
    real(dp), intent(inout) :: d(nat3)
    real(dp), intent(in)    :: c12_o(nqat, 2), c6_o(nqat, 2), sc_o(nqat, 2)
    real(dp), intent(in)    :: q_o(nqat, 2), q_h(nqat, 2), lam(2)
    real(dp), intent(inout) :: eqw_el(2), eqw_vdw(2)

    integer, parameter :: QW2_BLK = 256
    integer  :: k0, k1, nb, m, iq, i3, j3
    real(dp) :: wxO(QW2_BLK),  wyO(QW2_BLK),  wzO(QW2_BLK)
    real(dp) :: wxH1(QW2_BLK), wyH1(QW2_BLK), wzH1(QW2_BLK)
    real(dp) :: wxH2(QW2_BLK), wyH2(QW2_BLK), wzH2(QW2_BLK)
    real(dp) :: fxO(QW2_BLK),  fyO(QW2_BLK),  fzO(QW2_BLK)
    real(dp) :: fxH1(QW2_BLK), fyH1(QW2_BLK), fzH1(QW2_BLK)
    real(dp) :: fxH2(QW2_BLK), fyH2(QW2_BLK), fzH2(QW2_BLK)
    real(dp) :: qx(nqat), qy(nqat), qz(nqat), qfx(nqat), qfy(nqat), qfz(nqat)
    real(dp) :: xi, yi, zi, fxi, fyi, fzi
    real(dp) :: c12_1, c12_2, c6_1, c6_2, sc1, sc2, qO1, qO2, qH1, qH2, lam1, lam2
    real(dp) :: el1, el2, vdw1, vdw2
    real(dp) :: dxO, dyO, dzO, dxH1, dyH1, dzH1, dxH2, dyH2, dzH2
    real(dp) :: r2O_raw, r6O_raw, r2O, r2H1, r2H2, rO, rH1, rH2
    real(dp) :: r6O_1, r6O_2, V_aO_1, V_bO_1, V_aO_2, V_bO_2
    real(dp) :: VelO_1, VelO_2, VelH1_1, VelH2_1, VelH1_2, VelH2_2
    real(dp) :: dvO_1, dvO_2, dvO, dvH1, dvH2
    real(dp) :: dfOx, dfOy, dfOz, dfH1x, dfH1y, dfH1z, dfH2x, dfH2y, dfH2z

    if (nw <= 0 .or. nqat <= 0) return

    lam1 = lam(1)
    lam2 = lam(2)
    el1  = 0.0_dp
    el2  = 0.0_dp
    vdw1 = 0.0_dp
    vdw2 = 0.0_dp

    do iq = 1, nqat
      i3 = 3 * int(iqseq(iq)) - 3
      qx(iq)  = x(i3+1)
      qy(iq)  = x(i3+2)
      qz(iq)  = x(i3+3)
      qfx(iq) = 0.0_dp
      qfy(iq) = 0.0_dp
      qfz(iq) = 0.0_dp
    end do

    do k0 = 1, nw, QW2_BLK
      k1 = min(k0 + QW2_BLK - 1, nw)
      nb = k1 - k0 + 1

      do m = 1, nb
        j3 = 3 * int(nbqw(k0 + m - 1)) - 3
        wxO(m)  = x(j3+1); wyO(m)  = x(j3+2); wzO(m)  = x(j3+3)
        wxH1(m) = x(j3+4); wyH1(m) = x(j3+5); wzH1(m) = x(j3+6)
        wxH2(m) = x(j3+7); wyH2(m) = x(j3+8); wzH2(m) = x(j3+9)
        fxO(m)  = 0.0_dp;  fyO(m)  = 0.0_dp;  fzO(m)  = 0.0_dp
        fxH1(m) = 0.0_dp;  fyH1(m) = 0.0_dp;  fzH1(m) = 0.0_dp
        fxH2(m) = 0.0_dp;  fyH2(m) = 0.0_dp;  fzH2(m) = 0.0_dp
      end do

      do iq = 1, nqat
        xi    = qx(iq)
        yi    = qy(iq)
        zi    = qz(iq)
        c12_1 = c12_o(iq, 1)
        c12_2 = c12_o(iq, 2)
        c6_1  = c6_o(iq, 1)
        c6_2  = c6_o(iq, 2)
        sc1   = sc_o(iq, 1)
        sc2   = sc_o(iq, 2)
        qO1   = q_o(iq, 1)
        qO2   = q_o(iq, 2)
        qH1   = q_h(iq, 1)
        qH2   = q_h(iq, 2)

        fxi = 0.0_dp
        fyi = 0.0_dp
        fzi = 0.0_dp

        !$omp simd reduction(+:fxi,fyi,fzi,el1,el2,vdw1,vdw2)
        do m = 1, nb
          dxO  = wxO(m)  - xi
          dyO  = wyO(m)  - yi
          dzO  = wzO(m)  - zi
          dxH1 = wxH1(m) - xi
          dyH1 = wyH1(m) - yi
          dzH1 = wzH1(m) - zi
          dxH2 = wxH2(m) - xi
          dyH2 = wyH2(m) - yi
          dzH2 = wzH2(m) - zi

          r2O_raw = dxO*dxO + dyO*dyO + dzO*dzO
          r6O_raw = r2O_raw * r2O_raw * r2O_raw
          r2O     = 1.0_dp / r2O_raw
          r2H1    = 1.0_dp / (dxH1*dxH1 + dyH1*dyH1 + dzH1*dzH1)
          r2H2    = 1.0_dp / (dxH2*dxH2 + dyH2*dyH2 + dzH2*dzH2)

          rO  = sqrt(r2O)
          rH1 = sqrt(r2H1)
          rH2 = sqrt(r2H2)

          r6O_1  = 1.0_dp / (r6O_raw + sc1)
          V_aO_1 = c12_1 * r6O_1 * r6O_1
          V_bO_1 = c6_1  * r6O_1
          VelO_1 = qO1 * rO
          dvO_1  = r2O * (-VelO_1 - (12.0_dp * V_aO_1 - 6.0_dp * V_bO_1) * r6O_1 * r6O_raw) * lam1

          r6O_2  = 1.0_dp / (r6O_raw + sc2)
          V_aO_2 = c12_2 * r6O_2 * r6O_2
          V_bO_2 = c6_2  * r6O_2
          VelO_2 = qO2 * rO
          dvO_2  = r2O * (-VelO_2 - (12.0_dp * V_aO_2 - 6.0_dp * V_bO_2) * r6O_2 * r6O_raw) * lam2

          dvO = dvO_1 + dvO_2

          VelH1_1 = qH1 * rH1
          VelH2_1 = qH1 * rH2
          VelH1_2 = qH2 * rH1
          VelH2_2 = qH2 * rH2

          dvH1 = r2H1 * (-VelH1_1) * lam1 + r2H1 * (-VelH1_2) * lam2
          dvH2 = r2H2 * (-VelH2_1) * lam1 + r2H2 * (-VelH2_2) * lam2

          el1  = el1  + (VelO_1 + VelH1_1 + VelH2_1)
          el2  = el2  + (VelO_2 + VelH1_2 + VelH2_2)
          vdw1 = vdw1 + (V_aO_1 - V_bO_1)
          vdw2 = vdw2 + (V_aO_2 - V_bO_2)

          dfOx  = dvO  * dxO
          dfOy  = dvO  * dyO
          dfOz  = dvO  * dzO
          dfH1x = dvH1 * dxH1
          dfH1y = dvH1 * dyH1
          dfH1z = dvH1 * dzH1
          dfH2x = dvH2 * dxH2
          dfH2y = dvH2 * dyH2
          dfH2z = dvH2 * dzH2

          fxi = fxi - dfOx - dfH1x - dfH2x
          fyi = fyi - dfOy - dfH1y - dfH2y
          fzi = fzi - dfOz - dfH1z - dfH2z

          fxO(m)  = fxO(m)  + dfOx
          fyO(m)  = fyO(m)  + dfOy
          fzO(m)  = fzO(m)  + dfOz
          fxH1(m) = fxH1(m) + dfH1x
          fyH1(m) = fyH1(m) + dfH1y
          fzH1(m) = fzH1(m) + dfH1z
          fxH2(m) = fxH2(m) + dfH2x
          fyH2(m) = fyH2(m) + dfH2y
          fzH2(m) = fzH2(m) + dfH2z
        end do

        qfx(iq) = qfx(iq) + fxi
        qfy(iq) = qfy(iq) + fyi
        qfz(iq) = qfz(iq) + fzi
      end do

      do m = 1, nb
        j3 = 3 * int(nbqw(k0 + m - 1)) - 3
        d(j3+1) = d(j3+1) + fxO(m)
        d(j3+2) = d(j3+2) + fyO(m)
        d(j3+3) = d(j3+3) + fzO(m)
        d(j3+4) = d(j3+4) + fxH1(m)
        d(j3+5) = d(j3+5) + fyH1(m)
        d(j3+6) = d(j3+6) + fzH1(m)
        d(j3+7) = d(j3+7) + fxH2(m)
        d(j3+8) = d(j3+8) + fyH2(m)
        d(j3+9) = d(j3+9) + fzH2(m)
      end do
    end do

    do iq = 1, nqat
      i3 = 3 * int(iqseq(iq)) - 3
      d(i3+1) = d(i3+1) + qfx(iq)
      d(i3+2) = d(i3+2) + qfy(iq)
      d(i3+3) = d(i3+3) + qfz(iq)
    end do

    eqw_el(1)  = eqw_el(1)  + el1
    eqw_el(2)  = eqw_el(2)  + el2
    eqw_vdw(1) = eqw_vdw(1) + vdw1
    eqw_vdw(2) = eqw_vdw(2) + vdw2
  end subroutine qw_spc2_kernel

  ! ---------------------------------------------------------------------------
  ! Vectorized 2-state Q-atom / classical-solute (Q-P) kernel (standard softcore)
  ! Reuses the iq-grouped SoA Q-P table (build_qp_soa_table) and processes
  ! solute atoms in L1-resident blocks (QP2_BLK=256) with !$omp simd reductions.
  ! ---------------------------------------------------------------------------
  subroutine qp_std2_kernel(np, qp_j, nqat, iqseq, x, d, nat3, &
                            qscale, c12, c6, sc, has_lj, has_q, qeff, &
                            lam, eqp_el, eqp_vdw)
    integer, intent(in)     :: np, nqat, nat3
    integer, intent(in)     :: qp_j(np)
    integer(ai), intent(in) :: iqseq(nqat)
    real(dp), intent(in)    :: x(nat3)
    real(dp), intent(inout) :: d(nat3)
    real(dp), intent(in)    :: qscale(np, nqat)
    real(dp), intent(in)    :: c12(np, nqat, 2), c6(np, nqat, 2), sc(np, nqat, 2)
    logical, intent(in)     :: has_lj(nqat, 2), has_q(nqat)
    real(dp), intent(in)    :: qeff(nqat, 2), lam(2)
    real(dp), intent(inout) :: eqp_el(2), eqp_vdw(2)

    integer, parameter :: QP2_BLK = 256
    integer  :: k0, k1, nb, m, kk, iq, i3, j3
    real(dp) :: px(QP2_BLK), py(QP2_BLK), pz(QP2_BLK)
    real(dp) :: fx(QP2_BLK), fy(QP2_BLK), fz(QP2_BLK)
    real(dp) :: qx(nqat), qy(nqat), qz(nqat), qfx(nqat), qfy(nqat), qfz(nqat)
    logical  :: iq_active(nqat)
    real(dp) :: xi, yi, zi, fxi, fyi, fzi, qi1, qi2, lam1, lam2
    real(dp) :: el1, el2, vdw1, vdw2
    real(dp) :: dx, dy, dz, r2_raw, r6_raw, inv_r2, inv_r, qsc
    real(dp) :: r6_1, r6_2, va_1, vb_1, va_2, vb_2, vel_1, vel_2, dv_1, dv_2, dv
    real(dp) :: dfx, dfy, dfz

    if (np <= 0 .or. nqat <= 0) return

    lam1 = lam(1)
    lam2 = lam(2)
    el1  = 0.0_dp
    el2  = 0.0_dp
    vdw1 = 0.0_dp
    vdw2 = 0.0_dp

    do iq = 1, nqat
      i3 = 3 * int(iqseq(iq)) - 3
      qx(iq)  = x(i3+1)
      qy(iq)  = x(i3+2)
      qz(iq)  = x(i3+3)
      qfx(iq) = 0.0_dp
      qfy(iq) = 0.0_dp
      qfz(iq) = 0.0_dp
      iq_active(iq) = has_lj(iq, 1) .or. has_lj(iq, 2) .or. &
                      (has_q(iq) .and. (qeff(iq, 1) /= 0.0_dp .or. qeff(iq, 2) /= 0.0_dp))
    end do

    do k0 = 1, np, QP2_BLK
      k1 = min(k0 + QP2_BLK - 1, np)
      nb = k1 - k0 + 1

      do m = 1, nb
        j3 = 3 * qp_j(k0 + m - 1) - 3
        px(m) = x(j3+1)
        py(m) = x(j3+2)
        pz(m) = x(j3+3)
        fx(m) = 0.0_dp
        fy(m) = 0.0_dp
        fz(m) = 0.0_dp
      end do

      do iq = 1, nqat
        if (.not. iq_active(iq)) cycle
        xi  = qx(iq)
        yi  = qy(iq)
        zi  = qz(iq)
        qi1 = qeff(iq, 1)
        qi2 = qeff(iq, 2)
        fxi = 0.0_dp
        fyi = 0.0_dp
        fzi = 0.0_dp

        !$omp simd reduction(+:fxi,fyi,fzi,el1,el2,vdw1,vdw2)
        do m = 1, nb
          kk = k0 + m - 1
          dx = px(m) - xi
          dy = py(m) - yi
          dz = pz(m) - zi
          r2_raw = dx*dx + dy*dy + dz*dz
          r6_raw = r2_raw * r2_raw * r2_raw
          inv_r2 = 1.0_dp / r2_raw
          inv_r  = sqrt(inv_r2)

          qsc = qscale(kk, iq)

          r6_1  = 1.0_dp / (r6_raw + sc(kk, iq, 1))
          va_1  = c12(kk, iq, 1) * r6_1 * r6_1
          vb_1  = c6(kk, iq, 1)  * r6_1
          vel_1 = (qi1 * qsc) * inv_r
          dv_1  = inv_r2 * (-vel_1 - (12.0_dp * va_1 - 6.0_dp * vb_1) * r6_1 * r6_raw) * lam1

          r6_2  = 1.0_dp / (r6_raw + sc(kk, iq, 2))
          va_2  = c12(kk, iq, 2) * r6_2 * r6_2
          vb_2  = c6(kk, iq, 2)  * r6_2
          vel_2 = (qi2 * qsc) * inv_r
          dv_2  = inv_r2 * (-vel_2 - (12.0_dp * va_2 - 6.0_dp * vb_2) * r6_2 * r6_raw) * lam2

          dv  = dv_1 + dv_2
          dfx = dv * dx
          dfy = dv * dy
          dfz = dv * dz

          fxi = fxi - dfx
          fyi = fyi - dfy
          fzi = fzi - dfz
          fx(m) = fx(m) + dfx
          fy(m) = fy(m) + dfy
          fz(m) = fz(m) + dfz

          el1  = el1  + vel_1
          el2  = el2  + vel_2
          vdw1 = vdw1 + (va_1 - vb_1)
          vdw2 = vdw2 + (va_2 - vb_2)
        end do

        qfx(iq) = qfx(iq) + fxi
        qfy(iq) = qfy(iq) + fyi
        qfz(iq) = qfz(iq) + fzi
      end do

      do m = 1, nb
        j3 = 3 * qp_j(k0 + m - 1) - 3
        d(j3+1) = d(j3+1) + fx(m)
        d(j3+2) = d(j3+2) + fy(m)
        d(j3+3) = d(j3+3) + fz(m)
      end do
    end do

    do iq = 1, nqat
      if (.not. iq_active(iq)) cycle
      i3 = 3 * int(iqseq(iq)) - 3
      d(i3+1) = d(i3+1) + qfx(iq)
      d(i3+2) = d(i3+2) + qfy(iq)
      d(i3+3) = d(i3+3) + qfz(iq)
    end do

    eqp_el(1)  = eqp_el(1)  + el1
    eqp_el(2)  = eqp_el(2)  + el2
    eqp_vdw(1) = eqp_vdw(1) + vdw1
    eqp_vdw(2) = eqp_vdw(2) + vdw2
  end subroutine qp_std2_kernel

end module nb_fast
