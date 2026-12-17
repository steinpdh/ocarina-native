// Written by dm/android/tools/kmi.py from the phone's own modules: the Odin 3 kernel's interface numbers for ocn_cdsp_on (cdsp_on.c).
// Kernel 6.6.87-android15-8-maybe-dirty-4k: firmware 1.0.0.187 (Odin 3) and 1.0.0.256 (Odin 3 Portal) agree.
.section .init.text, "ax", @progbits
.balign 4
.word 0x36b1c5a6   // kCFI type hash of int (*)(void)
.global init_module
.type init_module, %function
init_module:
    hint #34
    b ocn_cdsp_init
.section .exit.text, "ax", @progbits
.balign 4
.word 0xa540670c   // kCFI type hash of void (*)(void)
.global cleanup_module
.type cleanup_module, %function
cleanup_module:
    hint #34
    b ocn_cdsp_exit
.section .modinfo, "a", @progbits
.asciz "name=ocn_cdsp_on"
.asciz "vermagic=6.6.87-android15-8-maybe-dirty-4k SMP preempt mod_unload modversions aarch64"
.asciz "license=Dual MIT/GPL"
.section __versions, "a", @progbits
.balign 8
.quad 0x4e276f37
.asciz "module_layout"
.balign 64, 0
.quad 0x92997ed8
.asciz "_printk"
.balign 64, 0
.quad 0x7c497915
.asciz "of_find_node_opts_by_path"
.balign 64, 0
.quad 0x8a964733
.asciz "of_find_property"
.balign 64, 0
.quad 0x1cbd13c2
.asciz "of_platform_device_create"
.balign 64, 0
.quad 0x80bc7084
.asciz "of_device_is_compatible"
.balign 64, 0
.section .gnu.linkonce.this_module, "aw", @progbits
.balign 64
.global __this_module
.type __this_module, %object
__this_module:
    .space 0x18
    .asciz "ocn_cdsp_on"
    .org __this_module + 0x188
    .quad init_module
    .org __this_module + 0x5b8
    .quad cleanup_module
    .org __this_module + 0x600
.size __this_module, 0x600
.section .plt, "ax", @progbits
.space 64
.section .init.plt, "ax", @progbits
.space 64
.section .text.ftrace_trampoline, "ax", @progbits
.space 64
.section .note.GNU-stack, "", @progbits
