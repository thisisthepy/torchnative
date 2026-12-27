/*
 * The C surface of torchnative's ExecuTorch runtime shim (issue #315, step R1;
 * issue #337, step R2b adds the XNNPACK delegate).
 *
 * Opaque handles and integer status codes only: no C++ type, no exception and
 * no ownership of a Python object crosses this boundary. A status is 0 for
 * success, an `executorch::runtime::Error` value (runtime/core/error.h, all
 * below 0x100), or one of the shim's own TN_ET_STATUS_* codes below (0x1000
 * and up, so they can never collide with a runtime code). The Rust side maps
 * one table for both.
 *
 * Lifetimes, which the caller (the Rust wrapper in src/lib.rs) upholds:
 *
 *   caller's program bytes  >=  tn_et_program  >=  every tn_et_method made from it
 *
 * `tn_et_program_load` does not copy: the shim's loader reads the caller's
 * bytes for as long as the Program lives. A method holds a pointer
 * to its program. Pointers this header hands out (names, sizes, output data)
 * are valid until the handle they came from is freed, and output data only
 * until the next set_input or execute on that method.
 *
 * Threads: a tn_et_method is not reentrant; one caller at a time. A
 * tn_et_program is read-only after load; the Rust wrapper still serializes
 * calls on it. The diagnostic log (`tn_et_take_log`) is per thread.
 */
#ifndef TORCHNATIVE_TN_ET_H
#define TORCHNATIVE_TN_ET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tn_et_program tn_et_program;
typedef struct tn_et_method tn_et_method;

/* executorch::runtime::Tag values (runtime/core/tag.h). */
#define TN_ET_TAG_NONE 0
#define TN_ET_TAG_TENSOR 1
#define TN_ET_TAG_STRING 2
#define TN_ET_TAG_DOUBLE 3
#define TN_ET_TAG_INT 4
#define TN_ET_TAG_BOOL 5

/* The shim's own status codes.
 *
 * BACKEND_NOT_REGISTERED: the program delegates to a backend id that is not in
 * the runtime's backend registry. The runtime itself answers Error::NotFound
 * for this (method.cpp, BackendDelegate::Init), the same code it uses for
 * other things; the shim checks first so the failure has its own name. */
#define TN_ET_STATUS_BACKEND_NOT_REGISTERED 0x1000

/* FLATC_ERROR (issue #357): tn_et_flatc_json_to_binary could not turn the JSON
 * into a binary; the message is the flatbuffers parser's own error string
 * (the one flatc prints), or the shim's for the checks flatc makes itself. */
#define TN_ET_STATUS_FLATC_ERROR 0x1001

/* Counter families for tn_et_method_counter_*. */
#define TN_ET_COUNT_OPERATOR_CALLS 0 /* per kernel, from "native_call_<op>" scopes */
#define TN_ET_COUNT_SCOPES 1         /* every profiling scope name the runtime opened */
#define TN_ET_COUNT_DELEGATE_OPS 2   /* operators a delegate's own profiler reported */
#define TN_ET_COUNT_DELEGATE_CALLS 3 /* per backend id, from "DELEGATE_CALL" scopes */

typedef struct {
  size_t num_inputs;
  size_t num_outputs;
  size_t num_planned_buffers;
  size_t num_backends;
  size_t num_instructions;
} tn_et_method_info;

typedef struct {
  int32_t tag;           /* TN_ET_TAG_* */
  int8_t scalar_type;    /* valid when tag == TN_ET_TAG_TENSOR */
  uint8_t memory_planned;
  size_t ndim;
  const int32_t* sizes;  /* ndim entries, owned by the program */
  const uint8_t* dim_order;
  size_t nbytes;
} tn_et_tensor_info;

typedef struct {
  int32_t tag;
  int8_t scalar_type;
  size_t ndim;
  const int32_t* sizes;
  const uint8_t* dim_order;
  const void* data;
  size_t nbytes;
  int64_t int_value;
  double double_value;
  uint8_t bool_value;
} tn_et_value;

/* Process-wide. Idempotent and thread-safe: installs the shim's PAL hooks
 * (log capture, abort report) and runs runtime_init(). Every other entry
 * point calls it, so a caller never sees an uninitialized PAL. */
int32_t tn_et_init(void);

/* Copies this thread's captured runtime log into buf (NUL-terminated,
 * truncated to cap) and clears it. Returns the untruncated length. */
size_t tn_et_take_log(char* buf, size_t cap);

/* Build facts. */
int32_t tn_et_event_tracer_enabled(void);
int32_t tn_et_program_verification_enabled(void);
size_t tn_et_kernel_count(void);
const char* tn_et_kernel_name(size_t index); /* NULL past the end */
size_t tn_et_backend_count(void);
const char* tn_et_backend_name(size_t index); /* NULL past the end */
/* 1 when the named backend is registered and its is_available() is true, 0
 * when it is registered and not available, -1 when it is not registered. */
int32_t tn_et_backend_available(const char* name);
/* The thread count of the ExecuTorch threadpool the XNNPACK backend runs on
 * (extension/threadpool, sized by upstream's default: performance cores, at
 * most 63). The first call creates the pool, as the first delegate init
 * would. -1 when the pool cannot be created (cpuinfo failed to initialize). */
int32_t tn_et_threadpool_threads(void);

/* Program. data must stay alive until tn_et_program_free, unchanged by the
 * caller, and must be aligned to alignof(max_align_t) (the runtime refuses
 * otherwise).
 *
 * release_loaded_data (issue #443): when non-zero, data must be memory the
 * caller owns outright and never reads again. The shim then gives back to the
 * system (madvise) the whole pages of each delegate segment and named-data
 * range once the delegates of the program have loaded and freed it as often
 * as they ever will, which is during the first tn_et_method_load of each
 * method. Loading a method a second time then fails with InvalidState and a
 * log line that says so; it never reads the released (zero) pages.
 * tn_et_program_released_bytes is how many bytes went back so far. */
int32_t tn_et_program_load(
    const uint8_t* data,
    size_t len,
    int32_t release_loaded_data,
    tn_et_program** out);
size_t tn_et_program_released_bytes(const tn_et_program* program);
void tn_et_program_free(tn_et_program* program);
size_t tn_et_program_num_methods(const tn_et_program* program);
const char* tn_et_program_method_name(const tn_et_program* program, size_t index);
int32_t tn_et_method_meta(const tn_et_program* program, const char* name,
                          tn_et_method_info* out);
int32_t tn_et_method_input_meta(const tn_et_program* program, const char* name,
                                size_t index, tn_et_tensor_info* out);
int32_t tn_et_method_output_meta(const tn_et_program* program, const char* name,
                                 size_t index, tn_et_tensor_info* out);
int32_t tn_et_method_planned_buffer_size(const tn_et_program* program,
                                         const char* name, size_t index,
                                         int64_t* out);
int32_t tn_et_method_backend_name(const tn_et_program* program, const char* name,
                                  size_t index, const char** out);

/* Method. The program must outlive the method. */
int32_t tn_et_method_load(const tn_et_program* program, const char* name,
                          tn_et_method** out);
void tn_et_method_free(tn_et_method* method);
size_t tn_et_method_num_inputs(const tn_et_method* method);
size_t tn_et_method_num_outputs(const tn_et_method* method);
/* Copies nbytes from data (one copy, into the planned arena or into a buffer
 * the method owns); data is not referenced after the call returns. */
int32_t tn_et_method_set_input(tn_et_method* method, size_t index,
                               int8_t scalar_type, const int64_t* sizes,
                               size_t ndim, const void* data, size_t nbytes);
int32_t tn_et_method_execute(tn_et_method* method);
int32_t tn_et_method_output(const tn_et_method* method, size_t index,
                            tn_et_value* out);
uint64_t tn_et_method_executions(const tn_et_method* method);
size_t tn_et_method_counter_count(const tn_et_method* method, int32_t family);
int32_t tn_et_method_counter_at(const tn_et_method* method, int32_t family,
                                size_t index, const char** name,
                                uint64_t* count);
void tn_et_method_reset_counters(tn_et_method* method);

/* JSON to flatbuffer binary, in process (issue #357; shim/tn_et_flatc.cpp).
 *
 * Does what `flatc --binary -o DIR SCHEMA.fbs DATA.json` does with flatc
 * 24.3.25's default options, the only flatc invocation exir and the XNNPACK
 * serializer make for an XNNPACK lowering (measured), and nothing else: parse
 * the schema, parse the JSON with the same parser, return the builder's
 * bytes. No file is read or written: an `include` in the schema is refused by
 * the parser ("unable to locate include file"), because the shim answers every
 * file lookup with "does not exist". The names are used in messages only.
 *
 * Returns 0 with *out (malloc'd, *out_len bytes), or TN_ET_STATUS_FLATC_ERROR
 * with *error (malloc'd, NUL-terminated). Never aborts on malformed input,
 * never throws. Free either pointer with tn_et_flatc_free. Thread-safe (one
 * call at a time: the parser's file hooks are process-global). */
int32_t tn_et_flatc_json_to_binary(const char* schema, size_t schema_len,
                                   const char* schema_name, const char* json,
                                   size_t json_len, const char* json_name,
                                   uint8_t** out, size_t* out_len,
                                   char** error);
/* Flatbuffer binary to JSON, in process (issue #21): what
 * `flatc --json --defaults-json --strict-json --raw-binary SCHEMA.fbs -- DATA`
 * writes, which is exir's `_flatc_decompile`, with one difference: the bytes
 * are verified against the schema's root table first, so a buffer that is not
 * one is refused with a message. Same contract as tn_et_flatc_json_to_binary:
 * *out is the JSON text (*out_len bytes, a NUL after them). */
int32_t tn_et_flatc_binary_to_json(const char* schema, size_t schema_len,
                                   const char* schema_name, const uint8_t* data,
                                   size_t data_len, uint8_t** out, size_t* out_len,
                                   char** error);
void tn_et_flatc_free(void* ptr);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TORCHNATIVE_TN_ET_H */
