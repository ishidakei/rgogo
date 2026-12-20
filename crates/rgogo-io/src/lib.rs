//! File input and output for rgogo: WAV, the libsnd formats, RIFF output.
//!
//! [`Mpge`] is the gogo.dll API (`MPGE_*`) as a Rust type, complete with
//! upstream's input and output devices; the command-line encoder and the DLL
//! are layers over it.
//!
//! | Upstream | Here |
//! | --- | --- |
//! | `file_io/gogo_io.c`, `engine/gogo_io.h` | [`gogo_io`] |
//! | `file_io/libsnd_io.c` | `libsnd_io`, the libsnd input device |
//! | `file_io/libsnd/` | [`libsnd`] |
//! | `engine/tool.c`, `engine/tool.h` | [`tool`] |
//! | `engine/filehead.h` | [`filehead`] |
//! | the file handling of `engine/gogo.c` | [`mpge`] |

pub mod filehead;
pub mod gogo_io;
pub mod libsnd;
mod libsnd_io;
pub mod mpge;
pub mod tool;

pub use gogo_io::{UserInput, UserInputFunc, UserOutputFunc, init_bench_input, init_bench_output};
pub use mpge::{Input, Mpge, Output};
pub use tool::MAX_FILE_LEN;

pub use rgogo_core::api;
pub use rgogo_core::api::Meret;
