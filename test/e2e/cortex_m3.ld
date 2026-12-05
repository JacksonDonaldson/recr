ENTRY(cortex_entry)
MEMORY {
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 16M
  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 32M
}
SECTIONS {
  .text : { *(.text .text.*) } > FLASH
  .rodata : { *(.rodata .rodata.*) } > FLASH
  .ARM.extab : { *(.ARM.extab*) } > FLASH
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > FLASH
  .data : { *(.data .data.*) } > RAM
  .bss (NOLOAD) : {
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(8);
    end = .;
    _end = .;
  } > RAM
  __stack_top = ORIGIN(RAM) + LENGTH(RAM) - 8;
}
