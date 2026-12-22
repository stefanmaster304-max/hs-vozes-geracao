package Parallel::ForkManager;
# Minimal local replacement for CPAN Parallel::ForkManager (not installed
# on this machine). Implements only what HTS Training.pl uses:
# new($max), set_waitpid_blocking_sleep, run_on_finish($cb),
# start($id) (pid in parent, 0 in child), finish, wait_all_children.
# Callback receives ($pid, $exit_status, $id) like the real module.
use strict;
use warnings;
use POSIX qw(WNOHANG);

sub new {
    my ($class, $max) = @_;
    return bless { max => $max || 1, children => {}, on_finish => undef }, $class;
}

sub set_waitpid_blocking_sleep { return 1; }

sub run_on_finish {
    my ($self, $cb) = @_;
    $self->{on_finish} = $cb;
    return 1;
}

sub _reap_one {
    my ($self, $blocking) = @_;
    my $pid = waitpid(-1, $blocking ? 0 : WNOHANG);
    return 0 if $pid <= 0;
    my $status = $?;
    my $id = delete $self->{children}{$pid};
    if ($self->{on_finish}) {
        $self->{on_finish}->($pid, $status, $id);
    }
    return 1;
}

sub start {
    my ($self, $id) = @_;
    while (scalar(keys %{$self->{children}}) >= $self->{max}) {
        $self->_reap_one(1);
    }
    my $pid = fork();
    die "fork failed: $!" unless defined $pid;
    if ($pid) {
        $self->{children}{$pid} = $id;
        return $pid;
    }
    return 0;
}

sub finish {
    my ($self, $exit) = @_;
    exit($exit || 0);
}

sub wait_all_children {
    my ($self) = @_;
    while (scalar(keys %{$self->{children}})) {
        $self->_reap_one(1);
    }
    return 1;
}

1;
