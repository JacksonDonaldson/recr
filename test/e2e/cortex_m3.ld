ENTRY(cortex_entry)
MEMORY {
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 16M
  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 0x017b6d00
  /* Keep the writable spares outside the address range used by ordinary data. */
  PATCH (rwx) : ORIGIN = 0x217b6d00, LENGTH = 4K
  STACK (rw) : ORIGIN = 0x217b8000, LENGTH = 0x00848000
}
SECTIONS {
  .text : { *(.text .text.*) } > FLASH
  .rodata : { *(.rodata .rodata.*) } > FLASH
  .ARM.extab : { *(.ARM.extab*) } > FLASH
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > FLASH
  .recr_storage : { *(.recr_storage) } > PATCH
  .data : { *(.data .data.*) } > RAM
  .bss (NOLOAD) : {
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(8);
    end = .;
    _end = .;
  } > RAM
  __heap_end = ORIGIN(PATCH);
  __stack_top = ORIGIN(STACK) + LENGTH(STACK) - 8;
}
