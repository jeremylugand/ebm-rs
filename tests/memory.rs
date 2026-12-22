//! How much memory models take, counted by the allocator: one test, so that
//! no other allocates at the same time.
#![cfg(feature = "train")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ebm::train::{EbmTrainer, Target};
use ebm::{Column, Ebm, LoadOptions, WriteOptions};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` as is.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(live, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What `f` returns, the bytes it leaves allocated, and the most it had.
fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let out = f();
    let kept = LIVE.load(Relaxed).saturating_sub(before);
    (out, kept, PEAK.load(Relaxed) - before)
}

#[test]
fn tables_take_eight_bytes_per_number() {
    let n = 1_500;
    let columns: Vec<Vec<f64>> = (1..=12)
        .map(|c| (0..n).map(|r| f64::from(r * 7919 * c % 1_009)).collect())
        .collect();
    let y: Vec<f64> = (0..n as usize)
        .map(|r| columns[0][r] + columns[1][r] * columns[2][r] / 1e3)
        .collect();
    let names: Vec<String> = (0..columns.len()).map(|i| format!("x{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let columns: Vec<Column> = columns.iter().map(|c| Column::Numbers(c)).collect();

    const BAGS: usize = 4;
    let trainer = EbmTrainer::regressor().outer_bags(BAGS).max_rounds(5);
    let (model, kept, _) = measure(|| trainer.fit(&names, &columns, Target::Values(&y)).unwrap());
    // Per cell: the score, its deviation, the bin's weight and every bag's.
    let cells: usize = model.terms().map(|t| t.scores().len()).sum();
    let tables = cells * (3 + BAGS) * 8;
    assert!(tables > 5_000_000, "too small to tell: {tables}");
    let limit = tables + tables / 10;
    assert!(
        kept < limit,
        "a trained model of {tables} bytes takes {kept}"
    );

    // Saving streams the text, over twice the size of the tables.
    let path = std::env::temp_dir().join(format!("ebm-rs-memory-{}.json", std::process::id()));
    let ((), _, peak) = measure(|| model.to_path(&path).unwrap());
    assert!(peak < 1_000_000, "saving takes {peak} bytes");
    let ((), _, peak) = measure(|| {
        let options = WriteOptions::new().keep_all_fields(false);
        model.to_writer_with(std::io::sink(), &options).unwrap();
    });
    assert!(peak < 1_000_000, "saving takes {peak} bytes");

    let options = LoadOptions::new().keep_all_fields(true);
    let (loaded, kept, _) = measure(|| Ebm::from_path_with(&path, &options).unwrap());
    let size = std::fs::metadata(&path).unwrap().len() as usize;
    std::fs::remove_file(&path).unwrap();
    assert!(
        kept < limit,
        "loading {tables} bytes of tables takes {kept}"
    );
    assert_eq!(loaded.n_terms(), model.n_terms());
    // Large files are parsed as they are read.
    assert!(size > 16 << 20, "too small to be streamed: {size}");
}
