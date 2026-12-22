// Written by dm/android/tools/kmi.py from the phone's own modules: the kernel's interface numbers for ocn_cdsp_on (cdsp_on.c).
// Kernel 5.15.123-g94ea6c79c823, clang CFI: the module's own __cfi_check, page-aligned, lets the kernel's checked calls into it through.
.section .text, "ax", @progbits
.balign 4096
.global __cfi_check
.type __cfi_check, %function
__cfi_check:
    hint #34
    ret
.size __cfi_check, . - __cfi_check
.section .init.text, "ax", @progbits
.balign 4
.global init_module
.type init_module, %function
init_module:
    hint #34
    b ocn_cdsp_init
.section .exit.text, "ax", @progbits
.balign 4
.global cleanup_module
.type cleanup_module, %function
cleanup_module:
    hint #34
    b ocn_cdsp_exit
.section .modinfo, "a", @progbits
.asciz "name=ocn_cdsp_on"
.asciz "vermagic=5.15.123-g94ea6c79c823 SMP preempt mod_unload modversions aarch64"
.asciz "license=Dual MIT/GPL"
.section __versions, "a", @progbits
.balign 8
.quad 0x0222dd63
.asciz "module_layout"
.balign 64, 0
.quad 0x92997ed8
.asciz "_printk"
.balign 64, 0
.quad 0x160c9308
.asciz "of_find_node_opts_by_path"
.balign 64, 0
.quad 0xba82ac8f
.asciz "of_find_property"
.balign 64, 0
.quad 0x9b0800fe
.asciz "of_platform_device_create"
.balign 64, 0
.quad 0xb953c4ef
.asciz "of_device_is_compatible"
.balign 64, 0
.section .gnu.linkonce.this_module, "aw", @progbits
.balign 64
.global __this_module
.type __this_module, %object
__this_module:
    .space 0x18
    .asciz "ocn_cdsp_on"
    .org __this_module + 0x178
    .quad init_module
    .org __this_module + 0x378
    .quad cleanup_module
    .org __this_module + 0x3c0
.size __this_module, 0x3c0
.section .plt, "ax", @progbits
.space 64
.section .init.plt, "ax", @progbits
.space 64
.section .text.ftrace_trampoline, "ax", @progbits
.space 64
.section .note.GNU-stack, "", @progbits
