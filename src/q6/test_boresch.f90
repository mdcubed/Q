!------------------------------------------------------------------------------!
! Unit tests for boresch 6-DOF orientational restraint kernel.                  !
!------------------------------------------------------------------------------!
program test_boresch
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use boresch
  implicit none

  real(8), parameter :: PI = 3.14159265358979323846_8
  real(8), parameter :: DEG2RAD = PI / 180.0_8
  integer :: failures

  failures = 0

  call test_iupac_sign_and_equilibrium(failures)
  call test_lambda_zero(failures)
  call test_random_geometries_fd_and_invariants(failures)
  call test_pi_wraparound_fd(failures)
  call test_collinear_guard(failures)

  if (failures /= 0) then
    write(*,'(a,i0)') 'boresch tests failed: ', failures
    error stop 1
  end if
  write(*,'(a)') 'boresch unit tests passed'

contains

  pure function cross3(u, v) result(w)
    real(8), intent(in) :: u(3), v(3)
    real(8) :: w(3)
    w(1) = u(2)*v(3) - u(3)*v(2)
    w(2) = u(3)*v(1) - u(1)*v(3)
    w(3) = u(1)*v(2) - u(2)*v(1)
  end function cross3

  subroutine check_fd_and_conservation(label, xA, xB, xC, x_a, x_b, x_c, &
                                       r0, thA0, thB0, phA0, phB0, phC0, &
                                       kr, kthA, kthB, kphA, kphB, kphC, &
                                       lambda_eff, nfail)
    character(*), intent(in) :: label
    real(8), intent(in) :: xA(3), xB(3), xC(3), x_a(3), x_b(3), x_c(3)
    real(8), intent(in) :: r0, thA0, thB0, phA0, phB0, phC0
    real(8), intent(in) :: kr, kthA, kthB, kphA, kphB, kphC, lambda_eff
    integer, intent(inout) :: nfail

    real(8), parameter :: h = 1.0e-6_8
    real(8) :: energy, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)
    real(8) :: pts(3,6), forces(3,6), ep, em, fd_force, max_err
    real(8) :: d1(3), d2(3), d3(3), d4(3), d5(3), d6(3), vtmp(6)
    real(8) :: sum_f(3), net_torque(3)
    integer :: ia_idx, comp

    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                      r0, thA0, thB0, phA0, phB0, phC0, &
                      kr, kthA, kthB, kphA, kphB, kphC, &
                      lambda_eff, energy, fA, fB, fC, f_a, f_b, f_c, vals)

    if (.not. ieee_is_finite(energy)) then
      write(*,'(a)') 'FAIL '//trim(label)//': non-finite energy'
      nfail = nfail + 1
      return
    end if

    pts(:,1) = xA
    pts(:,2) = xB
    pts(:,3) = xC
    pts(:,4) = x_a
    pts(:,5) = x_b
    pts(:,6) = x_c

    forces(:,1) = fA
    forces(:,2) = fB
    forces(:,3) = fC
    forces(:,4) = f_a
    forces(:,5) = f_b
    forces(:,6) = f_c

    max_err = 0.0_8
    do ia_idx = 1, 6
      do comp = 1, 3
        pts(comp, ia_idx) = pts(comp, ia_idx) + h
        call eval_boresch(pts(:,1), pts(:,2), pts(:,3), pts(:,4), pts(:,5), pts(:,6), &
                          r0, thA0, thB0, phA0, phB0, phC0, &
                          kr, kthA, kthB, kphA, kphB, kphC, &
                          lambda_eff, ep, d1, d2, d3, d4, d5, d6, vtmp)
        pts(comp, ia_idx) = pts(comp, ia_idx) - 2.0_8 * h
        call eval_boresch(pts(:,1), pts(:,2), pts(:,3), pts(:,4), pts(:,5), pts(:,6), &
                          r0, thA0, thB0, phA0, phB0, phC0, &
                          kr, kthA, kthB, kphA, kphB, kphC, &
                          lambda_eff, em, d1, d2, d3, d4, d5, d6, vtmp)
        pts(comp, ia_idx) = pts(comp, ia_idx) + h

        fd_force = -(ep - em) / (2.0_8 * h)
        max_err = max(max_err, abs(forces(comp, ia_idx) - fd_force))
      end do
    end do

    if (.not. ieee_is_finite(max_err) .or. max_err >= 1.0e-6_8) then
      write(*,'(a,es16.8)') 'FAIL '//trim(label)//' FD force max_err = ', max_err
      nfail = nfail + 1
    end if

    sum_f = fA + fB + fC + f_a + f_b + f_c
    if (sqrt(dot_product(sum_f, sum_f)) >= 1.0e-12_8) then
      write(*,'(a,es16.8)') 'FAIL '//trim(label)//' Newton 3rd law |sum f| = ', &
        sqrt(dot_product(sum_f, sum_f))
      nfail = nfail + 1
    end if

    net_torque = cross3(xA, fA) + cross3(xB, fB) + cross3(xC, fC) + &
                 cross3(x_a, f_a) + cross3(x_b, f_b) + cross3(x_c, f_c)
    if (sqrt(dot_product(net_torque, net_torque)) >= 1.0e-11_8) then
      write(*,'(a,es16.8)') 'FAIL '//trim(label)//' net torque |tau| = ', &
        sqrt(dot_product(net_torque, net_torque))
      nfail = nfail + 1
    end if
  end subroutine check_fd_and_conservation

  subroutine test_iupac_sign_and_equilibrium(nfail)
    integer, intent(inout) :: nfail
    real(8) :: xC(3), xB(3), xA(3), x_a(3), x_b(3), x_c(3)
    real(8) :: energy, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)

    ! Construct C-B-A-a with dihedral = +90 deg under IUPAC convention:
    ! B at (0,0,0), A at (0,0,1), C at (1,0,0), a at (0,1,1) -> phA = +pi/2.
    xC  = (/ 1.0_8, 0.0_8, 0.0_8 /)
    xB  = (/ 0.0_8, 0.0_8, 0.0_8 /)
    xA  = (/ 0.0_8, 0.0_8, 1.0_8 /)
    x_a = (/ 0.0_8, 1.0_8, 1.0_8 /)
    x_b = (/ 0.0_8, 1.0_8, 2.0_8 /)
    x_c = (/ 1.0_8, 2.0_8, 2.5_8 /)

    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                      1.0_8, 0.5_8*PI, 0.5_8*PI, 0.5_8*PI, 0.0_8, 0.0_8, &
                      10.0_8, 20.0_8, 20.0_8, 30.0_8, 30.0_8, 30.0_8, &
                      1.0_8, energy, fA, fB, fC, f_a, f_b, f_c, vals)

    if (abs(vals(1) - 1.0_8) > 1.0e-12_8) then
      write(*,'(a,es16.8)') 'FAIL IUPAC r = ', vals(1)
      nfail = nfail + 1
    end if
    if (abs(vals(2) - 0.5_8*PI) > 1.0e-12_8) then
      write(*,'(a,es16.8)') 'FAIL IUPAC thA = ', vals(2)
      nfail = nfail + 1
    end if
    if (abs(vals(4) - 0.5_8*PI) > 1.0e-12_8) then
      write(*,'(a,es16.8)') 'FAIL IUPAC phA = ', vals(4)
      nfail = nfail + 1
    end if

    ! Equilibrium geometry must give zero energy and zero forces.
    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                      vals(1), vals(2), vals(3), vals(4), vals(5), vals(6), &
                      10.0_8, 20.0_8, 30.0_8, 40.0_8, 50.0_8, 60.0_8, &
                      1.0_8, energy, fA, fB, fC, f_a, f_b, f_c, vals)
    if (abs(energy) > 1.0e-14_8) then
      write(*,'(a,es16.8)') 'FAIL equilibrium energy = ', energy
      nfail = nfail + 1
    end if
    if (max(maxval(abs(fA)), maxval(abs(fB)), maxval(abs(fC)), &
            maxval(abs(f_a)), maxval(abs(f_b)), maxval(abs(f_c))) > 1.0e-14_8) then
      write(*,'(a)') 'FAIL equilibrium forces non-zero'
      nfail = nfail + 1
    end if
  end subroutine test_iupac_sign_and_equilibrium

  subroutine test_lambda_zero(nfail)
    integer, intent(inout) :: nfail
    real(8) :: xA(3), xB(3), xC(3), x_a(3), x_b(3), x_c(3)
    real(8) :: energy, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)

    xC  = (/ -1.2_8,  0.4_8,  0.3_8 /)
    xB  = (/  0.1_8, -0.3_8,  0.8_8 /)
    xA  = (/  1.5_8,  0.2_8,  1.1_8 /)
    x_a = (/  3.7_8,  1.0_8,  0.5_8 /)
    x_b = (/  4.2_8,  2.3_8,  1.2_8 /)
    x_c = (/  5.1_8,  1.9_8,  2.4_8 /)

    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                      2.0_8, 1.1_8, 1.3_8, 0.2_8, -0.5_8, 1.0_8, &
                      15.0_8, 25.0_8, 25.0_8, 35.0_8, 35.0_8, 35.0_8, &
                      0.0_8, energy, fA, fB, fC, f_a, f_b, f_c, vals)

    if (energy /= 0.0_8) then
      write(*,'(a,es16.8)') 'FAIL lambda=0 energy = ', energy
      nfail = nfail + 1
    end if
    if (max(maxval(abs(fA)), maxval(abs(fB)), maxval(abs(fC)), &
            maxval(abs(f_a)), maxval(abs(f_b)), maxval(abs(f_c))) /= 0.0_8) then
      write(*,'(a)') 'FAIL lambda=0 forces non-zero'
      nfail = nfail + 1
    end if
  end subroutine test_lambda_zero

  subroutine test_random_geometries_fd_and_invariants(nfail)
    integer, intent(inout) :: nfail
    integer :: idx, seed_n
    integer, allocatable :: seed(:)
    real(8) :: coords(3,6), u(3), v(3), s1, s2
    real(8) :: r0, thA0, thB0, phA0, phB0, phC0
    real(8) :: kr, kthA, kthB, kphA, kphB, kphC, lam
    character(len=32) :: lbl

    call random_seed(size=seed_n)
    allocate(seed(seed_n))
    seed = 20261128
    call random_seed(put=seed)
    deallocate(seed)

    do idx = 1, 50
      do
        call random_number(coords)
        coords = 4.0_8 * (coords - 0.5_8)
        if (all_triples_valid(coords)) exit
      end do

      call random_number(u)
      call random_number(v)
      r0   = 1.5_8 + 3.0_8 * u(1)
      thA0 = 0.3_8 + 2.2_8 * u(2)
      thB0 = 0.3_8 + 2.2_8 * u(3)
      phA0 = (2.0_8 * v(1) - 1.0_8) * PI
      phB0 = (2.0_8 * v(2) - 1.0_8) * PI
      phC0 = (2.0_8 * v(3) - 1.0_8) * PI

      call random_number(s1)
      call random_number(s2)
      kr   = 5.0_8 + 20.0_8 * s1
      kthA = 10.0_8 + 30.0_8 * s2
      kthB = 10.0_8 + 30.0_8 * s1
      kphA = 10.0_8 + 30.0_8 * s2
      kphB = 10.0_8 + 30.0_8 * s1
      kphC = 10.0_8 + 30.0_8 * s2
      lam  = 0.25_8 + 0.75_8 * s1

      write(lbl,'(a,i0)') 'rand_', idx
      call check_fd_and_conservation(lbl, &
        coords(:,3), coords(:,2), coords(:,1), coords(:,4), coords(:,5), coords(:,6), &
        r0, thA0, thB0, phA0, phB0, phC0, kr, kthA, kthB, kphA, kphB, kphC, lam, nfail)
    end do
  end subroutine test_random_geometries_fd_and_invariants

  logical function all_triples_valid(p)
    real(8), intent(in) :: p(3,6)
    integer :: k
    real(8) :: v1(3), v2(3), c(3), n1, n2, nc
    all_triples_valid = .true.
    do k = 1, 4
      v1 = p(:,k) - p(:,k+1)
      v2 = p(:,k+2) - p(:,k+1)
      n1 = sqrt(dot_product(v1, v1))
      n2 = sqrt(dot_product(v2, v2))
      c  = cross3(v1, v2)
      nc = sqrt(dot_product(c, c))
      if (n1 < 0.4_8 .or. n2 < 0.4_8 .or. nc < 0.1_8 * n1 * n2) then
        all_triples_valid = .false.
        return
      end if
    end do
  end function all_triples_valid

  subroutine test_pi_wraparound_fd(nfail)
    integer, intent(inout) :: nfail
    real(8) :: xC(3), xB(3), xA(3), x_a(3), x_b(3), x_c(3)
    real(8) :: ang_p, ang_m, e_p, e_m, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)

    ! Construct geometry where ALL THREE dihedrals phA, phB, phC sit right near +/-179.9 deg.
    ! C=(1,0,0), B=(0,0,0), A=(0,0,1.5), a=(-cos(0.1), +sin(0.1), 1.5) -> phA = +179.9 deg
    ! For B-A-a-b: A=(0,0,1.5), a=(-1,0,1.5) approx, b=(0, +sin, 3) -> adjust b, c so phB, phC ~ +/-179.9 deg.
    ang_p =  179.9_8 * DEG2RAD
    ang_m = -179.9_8 * DEG2RAD

    xC  = (/ 1.0_8, 0.0_8, 0.0_8 /)
    xB  = (/ 0.0_8, 0.0_8, 0.0_8 /)
    xA  = (/ 0.0_8, 0.0_8, 1.5_8 /)

    ! +179.9 deg side for phA, phB, phC
    x_a = (/ -cos(0.1_8*DEG2RAD),  sin(0.1_8*DEG2RAD), 1.5_8 /)
    x_b = (/ -1.0_8,               0.0_8,              3.0_8 /)
    x_c = (/  0.0_8,               0.0_8,              3.0_8 /)
    ! Wait: let's shift x_b slightly in -y and x_c slightly in +y so phB and phC are near +/-179.9 deg too:
    x_b = (/ -1.0_8,              -0.002_8,            3.0_8 /)
    x_c = (/  0.0_8,               0.002_8,            3.0_8 /)

    call check_fd_and_conservation('wrap_plus_179.9', xA, xB, xC, x_a, x_b, x_c, &
      1.0_8, 0.5_8*PI, 0.5_8*PI, ang_m, ang_m, ang_m, &
      10.0_8, 20.0_8, 20.0_8, 40.0_8, 40.0_8, 40.0_8, 1.0_8, nfail)

    ! Verify continuity across +179.9 deg and -179.9 deg with target +180 deg.
    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
      1.0_8, 0.5_8*PI, 0.5_8*PI, PI, PI, PI, &
      0.0_8, 0.0_8, 0.0_8, 50.0_8, 0.0_8, 0.0_8, 1.0_8, e_p, fA, fB, fC, f_a, f_b, f_c, vals)

    ! -179.9 deg side for phA, phB, phC
    x_a = (/ -cos(0.1_8*DEG2RAD), -sin(0.1_8*DEG2RAD), 1.5_8 /)
    x_b = (/ -1.0_8,               0.002_8,            3.0_8 /)
    x_c = (/  0.0_8,              -0.002_8,            3.0_8 /)
    call check_fd_and_conservation('wrap_minus_179.9', xA, xB, xC, x_a, x_b, x_c, &
      1.0_8, 0.5_8*PI, 0.5_8*PI, ang_p, ang_p, ang_p, &
      10.0_8, 20.0_8, 20.0_8, 40.0_8, 40.0_8, 40.0_8, 1.0_8, nfail)

    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
      1.0_8, 0.5_8*PI, 0.5_8*PI, PI, PI, PI, &
      0.0_8, 0.0_8, 0.0_8, 50.0_8, 0.0_8, 0.0_8, 1.0_8, e_m, fA, fB, fC, f_a, f_b, f_c, vals)

    if (abs(e_p - e_m) > 1.0e-12_8) then
      write(*,'(a,2es16.8)') 'FAIL wrap symmetry e_p vs e_m: ', e_p, e_m
      nfail = nfail + 1
    end if
  end subroutine test_pi_wraparound_fd

  subroutine test_collinear_guard(nfail)
    integer, intent(inout) :: nfail
    real(8) :: xC(3), xB(3), xA(3), x_a(3), x_b(3), x_c(3)
    real(8) :: energy, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)

    ! Collinear chain along z-axis.
    xC  = (/ 0.0_8, 0.0_8, 0.0_8 /)
    xB  = (/ 0.0_8, 0.0_8, 1.0_8 /)
    xA  = (/ 0.0_8, 0.0_8, 2.0_8 /)
    x_a = (/ 0.0_8, 0.0_8, 3.0_8 /)
    x_b = (/ 0.0_8, 0.0_8, 4.0_8 /)
    x_c = (/ 0.0_8, 0.0_8, 5.0_8 /)

    call eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                      2.0_8, 1.5_8, 1.5_8, 0.5_8, 0.5_8, 0.5_8, &
                      10.0_8, 20.0_8, 20.0_8, 30.0_8, 30.0_8, 30.0_8, &
                      1.0_8, energy, fA, fB, fC, f_a, f_b, f_c, vals)

    if (.not. ieee_is_finite(energy) .or. &
        .not. all(ieee_is_finite(fA)) .or. .not. all(ieee_is_finite(fB)) .or. &
        .not. all(ieee_is_finite(fC)) .or. .not. all(ieee_is_finite(f_a)) .or. &
        .not. all(ieee_is_finite(f_b)) .or. .not. all(ieee_is_finite(f_c))) then
      write(*,'(a)') 'FAIL collinear guard produced non-finite values'
      nfail = nfail + 1
    end if
  end subroutine test_collinear_guard

end program test_boresch
