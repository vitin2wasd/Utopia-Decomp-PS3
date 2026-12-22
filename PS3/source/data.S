/* Embeds the exported game data blob into the EBOOT image. */
	.section .rodata
	.balign 128
	.global gamedata_bin
	.global gamedata_bin_end
gamedata_bin:
	.incbin "../data/gamedata.bin"
gamedata_bin_end:
