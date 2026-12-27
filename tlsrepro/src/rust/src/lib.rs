use std::cell::{Cell, RefCell};

thread_local! {
    static COUNT: Cell<u64> = const { Cell::new(0) };
    static TEXT: RefCell<String> = RefCell::new(String::from("tls"));
    static WIDE: Cell<Wide> = const { Cell::new(Wide([0; 8])) };
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Wide([u64; 8]);

#[no_mangle]
pub extern "C" fn tls_const_cell() -> i32 {
    COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get() as i32
    })
}

#[no_mangle]
pub extern "C" fn tls_lazy_string() -> i32 {
    TEXT.with(|t| {
        t.borrow_mut().push('!');
        t.borrow().len() as i32
    })
}

#[no_mangle]
pub extern "C" fn tls_aligned() -> i32 {
    WIDE.with(|w| {
        let addr = w as *const Cell<Wide> as usize;
        (addr % 64) as i32
    })
}
